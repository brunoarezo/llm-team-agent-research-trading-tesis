import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (30, 300, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    spread = np.log(df_a["close"]) - np.log(df_b["close"])
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - media) / sigma

    signo = np.sign(spread - media)
    signo_prev = signo.shift(1)
    cambio_signo = (signo != signo_prev) & signo_prev.notna()
    cruces_en_ventana = cambio_signo.rolling(window=ventana, min_periods=1).sum()
    cruzo_reciente = cruces_en_ventana > 0

    df = pd.DataFrame(index=df_a.index)
    df["spread"] = spread
    df["media"] = media
    df["sigma"] = sigma
    df["zscore"] = zscore
    df["cruzo_reciente"] = cruzo_reciente
    df["umbral_z_sup"] = umbral_z
    df["umbral_z_inf"] = -umbral_z
    df["umbral_salida"] = umbral_salida
    df["hold_max"] = hold_max
    return df


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max)
    z = ind["zscore"].values
    cruzo = ind["cruzo_reciente"].values
    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    pos = 0
    barras_en_pos = 0

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue

        if pos == 0:
            if zi < -umbral_z and cruzo[i]:
                pos = 1
                barras_en_pos = 0
                entradas_largo.iloc[i] = True
            elif zi > umbral_z and cruzo[i]:
                pos = -1
                barras_en_pos = 0
                entradas_corto.iloc[i] = True
        elif pos == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                pos = 0
                barras_en_pos = 0
        elif pos == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                pos = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto