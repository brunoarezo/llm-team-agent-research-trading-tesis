import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "ventana": (60, 300, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.2, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    # df_a = usdcad, df_b = usdchf. El dólar es numerador común: el
    # log-cociente cancela el factor dólar y deja el diferencial CAD-CHF.
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desviacion
    z = z.replace([np.inf, -np.inf], np.nan)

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


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"].to_numpy()
    n = len(z)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    # Máquina de estados: 0 = plano, 1 = largo el spread, -1 = corto el spread.
    # Cada barra usa únicamente z[t] (ya calculado sin fuga de futuro en
    # `indicators`, con rolling estrictamente pasado) y el estado heredado de
    # barras anteriores, por lo que no hay uso de información posterior.
    state = 0
    bars_in_pos = 0

    for t in range(n):
        zt = z[t]
        if math.isnan(zt):
            continue

        if state == 0:
            if zt < -umbral_entrada:
                entradas_largo[t] = True
                state = 1
                bars_in_pos = 0
            elif zt > umbral_entrada:
                entradas_corto[t] = True
                state = -1
                bars_in_pos = 0

        elif state == 1:
            bars_in_pos += 1
            if zt >= -umbral_salida or bars_in_pos >= hold_max:
                salidas_largo[t] = True
                state = 0
                bars_in_pos = 0

        elif state == -1:
            bars_in_pos += 1
            if zt <= umbral_salida or bars_in_pos >= hold_max:
                salidas_corto[t] = True
                state = 0
                bars_in_pos = 0

    idx = ind.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )