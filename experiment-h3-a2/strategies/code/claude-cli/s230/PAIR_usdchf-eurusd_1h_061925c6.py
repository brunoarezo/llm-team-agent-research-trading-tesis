import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Estrategia: Reversión del spread usdchf-eurusd por dislocación del franco
# frente al euro (pairs_mean_reversion).
#
# Spread = log(usdchf) + log(eurusd)  ->  aproxima log(eurchf) con la pata
# dólar mayormente cancelada. Se opera reversión a la media de ese spread
# usando un z-score móvil calculado solo con información de barras cerradas.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (20, 200, "int"),      # ventana (barras 1h) para media/desv. del spread
    "z_entrada": (1.0, 3.0, "float"), # umbral de z-score para abrir posición
    "z_salida": (0.0, 1.0, "float"),  # umbral de |z| para cerrar por reversión
    "hold_max": (10, 200, "int"),     # máximo de barras en posición antes de forzar salida
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    """
    df_a = usdchf, df_b = eurusd (mismo orden que instrumentos declarados).
    Devuelve el spread y sus estadísticos móviles, todos calculados solo
    con datos hasta la barra actual (barras cerradas).
    """
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a + log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desviacion

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "z": z,
        },
        index=spread.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    """
    Largo del spread  = comprar usdchf, vender eurusd (spread barato, z muy negativo).
    Corto del spread  = vender usdchf, comprar eurusd (spread caro, z muy positivo).

    Salida por reversión (|z| < z_salida) o por tiempo máximo en posición
    (hold_max barras), lo que ocurra primero. Se recorre la serie de forma
    secuencial (máquina de estados) porque la salida depende del número de
    barras transcurridas desde la entrada, algo que no se puede expresar
    con operaciones vectorizadas sin usar información futura.
    """
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max)
    z = ind["z"]

    idx = z.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_values = z.to_numpy()

    for i in range(len(idx)):
        zi = z_values[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_entrada:
                entradas_largo.iat[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entrada:
                entradas_corto.iat[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_salida or bars_in_pos >= hold_max:
                salidas_largo.iat[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_salida or bars_in_pos >= hold_max:
                salidas_corto.iat[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto