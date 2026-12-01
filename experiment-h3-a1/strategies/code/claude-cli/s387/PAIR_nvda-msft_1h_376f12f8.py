import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "trades_ventana": (3, 15, "int"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, trades_ventana, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, trades_ventana, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, trades_ventana, hold_max)
    z = ind["z"]
    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values

    # Estado de la posición del spread: 0 = plano, 1 = largo spread, -1 = corto spread
    posicion = 0
    barras_en_posicion = 0

    # Historial de retornos de operaciones cerradas (signo de la ganancia, aproximado
    # por el movimiento de z contra la entrada durante la operación) para el interruptor.
    retornos_cerrados = []

    # Precio relativo (spread) para medir ganancia/perdida de la operación cerrada
    spread_vals = ind["spread"].values
    entrada_spread = np.nan
    entrada_signo = 0  # +1 si se entró largo spread, -1 si se entró corto spread

    # Marca si, tras una racha adversa, ya se produjo el cruce por cero requerido
    # para reactivar el interruptor.
    bloqueado = False
    signo_z_anterior = 0.0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            signo_z_anterior = 0.0
            continue

        # Actualizar cruce por cero (para desbloquear el interruptor)
        if bloqueado:
            if (signo_z_anterior < 0 and zi >= 0) or (signo_z_anterior > 0 and zi <= 0) or zi == 0:
                bloqueado = False

        # Gestion de posicion abierta: evaluar salida primero
        if posicion != 0:
            barras_en_posicion += 1
            salir = (abs(zi) < umbral_z_salida) or (barras_en_posicion >= hold_max)
            if salir:
                # Calcular retorno aproximado de la operacion cerrada:
                # si se entro largo spread (compra barato), ganancia si el spread subio.
                spread_actual = spread_vals[i]
                if not np.isnan(entrada_spread):
                    variacion = spread_actual - entrada_spread
                    retorno_trade = entrada_signo * variacion
                    retornos_cerrados.append(retorno_trade)
                    if len(retornos_cerrados) > trades_ventana:
                        retornos_cerrados.pop(0)
                    if len(retornos_cerrados) == trades_ventana and sum(retornos_cerrados) < 0:
                        bloqueado = True

                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True

                posicion = 0
                barras_en_posicion = 0
                entrada_spread = np.nan
                entrada_signo = 0

        # Evaluar entrada solo si estamos planos (no se permite solapar entrada/salida misma barra)
        if posicion == 0:
            interruptor_activo = not bloqueado
            if interruptor_activo:
                if zi < -umbral_z_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                    entrada_spread = spread_vals[i]
                    entrada_signo = 1
                elif zi > umbral_z_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_posicion = 0
                    entrada_spread = spread_vals[i]
                    entrada_signo = -1

        signo_z_anterior = zi

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto