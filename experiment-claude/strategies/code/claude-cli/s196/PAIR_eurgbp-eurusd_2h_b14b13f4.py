import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Estrategia de pares: reversión del error triangular eurgbp / eurusd.
#
# df_a  -> eurgbp (velas de 2h, columnas open, high, low, close, volume)
# df_b  -> eurusd (velas de 2h, columnas open, high, low, close, volume)
#
# s_t = log(close_eurgbp) - log(close_eurusd)
# Es, salvo constante aditiva, el inverso de log(gbpusd), pero construido con
# dos libros de órdenes independientes. Cuando el flujo entra por el cruce
# (Londres) y el eurusd no lo acompaña, el residuo triangular se abre y un
# arbitrajista está obligado a cerrarlo -> reversión a la media del residuo.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (30, 150, "int"),          # lookback para media/std del spread
    "umbral_entrada": (1.0, 3.0, "float"),  # z-score para abrir
    "umbral_salida": (0.0, 1.5, "float"),   # z-score para cerrar por reversión
    "umbral_stop": (2.5, 5.0, "float"),     # z-score para cerrar por stop
    "hold_max": (10, 120, "int"),           # barras máximas en la operación
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    """
    Valores continuos intermedios de la estrategia. Todo se calcula con
    barras CERRADAS y ventanas móviles hacia atrás (sin center=True, sin
    shift negativo, sin estadísticos sobre la serie completa).
    """
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Log-cociente: cancela el euro, deja el residuo triangular.
    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desvio = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desvio

    # Filtro de "residuo real vs ruido de comillas": la volatilidad del
    # spread debe estar por encima de su propia mediana histórica
    # (ventana*2 barras hacia atrás, sin adelantar información).
    desvio_mediana = desvio.rolling(window=ventana * 2, min_periods=ventana * 2).median()
    filtro_valido = desvio > desvio_mediana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    out["desvio_mediana"] = desvio_mediana
    out["filtro_valido"] = filtro_valido.fillna(False)

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    """
    Largo del spread = largo eurgbp + corto eurusd (spread barato, z muy negativo).
    Corto del spread = corto eurgbp + largo eurusd (spread caro, z muy positivo).

    Se usa una máquina de estados secuencial (solo mira presente y pasado)
    para poder aplicar simultáneamente: reversión a la media, stop por
    exceso de desviación y límite de barras en la operación (hold_max).
    Esto garantiza también la exclusión mutua entre las cuatro señales.
    """
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max)
    z = ind["z"]
    valido = ind["filtro_valido"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_trade = 0

    z_vals = z.to_numpy()
    valido_vals = valido.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue
        vi = bool(valido_vals[i])

        if posicion == 0:
            if vi and zi <= -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_trade = 0
            elif vi and zi >= umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_trade = 0

        elif posicion == 1:
            barras_en_trade += 1
            if abs(zi) <= umbral_salida or abs(zi) >= umbral_stop or barras_en_trade >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_trade = 0

        elif posicion == -1:
            barras_en_trade += 1
            if abs(zi) <= umbral_salida or abs(zi) >= umbral_stop or barras_en_trade >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_trade = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto