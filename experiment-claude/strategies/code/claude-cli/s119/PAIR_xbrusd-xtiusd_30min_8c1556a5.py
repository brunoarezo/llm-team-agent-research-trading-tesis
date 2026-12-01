import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (400, 800, "int"),
    "umbral_z": (1.5, 3.5, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (20, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    std = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (log_ratio - media) / std

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media_movil"] = media
    out["std_movil"] = std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max)
    z = ind["z"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if (en_largo or en_corto) else 0
            continue

        if en_largo:
            barras_en_pos += 1
            if zi > -umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
            continue

        if en_corto:
            barras_en_pos += 1
            if zi < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
            continue

        if zi < -umbral_z:
            entradas_largo.iloc[i] = True
            en_largo = True
            barras_en_pos = 0
        elif zi > umbral_z:
            entradas_corto.iloc[i] = True
            en_corto = True
            barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto