import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "hold_max": (24, 150, "int"),
}


def _zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a + log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desvio = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desvio.replace(0, np.nan)
    return spread, media, desvio, z


def indicators(df_a, df_b, ventana, umbral_z, umbral_stop, hold_max):
    spread, media, desvio, z = _zscore(df_a, df_b, ventana)
    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_stop, hold_max):
    _, _, _, z = _zscore(df_a, df_b, ventana)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.values
    posicion = 0  # 0: plana, 1: larga, -1: corta
    barras_en_pos = 0

    for i in range(n):
        zv = z_vals[i]

        if np.isnan(zv):
            continue

        if posicion == 0:
            if zv < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zv > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zv >= 0 or zv < -umbral_stop or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zv <= 0 or zv > umbral_stop or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto