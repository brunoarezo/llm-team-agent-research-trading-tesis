import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "min_disp": (0.001, 0.05, "float"),
    "hold_max": (5, 120, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, min_disp, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    disp = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    zscore = (log_ratio - media) / disp

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["disp"] = disp
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, min_disp, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, min_disp, hold_max)
    zscore = ind["zscore"]
    disp = ind["disp"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.to_numpy()
    disp_vals = disp.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        z = z_vals[i]
        d = disp_vals[i]

        if np.isnan(z) or np.isnan(d):
            continue

        if en_largo:
            barras_en_pos += 1
            if z >= -z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
            continue

        if en_corto:
            barras_en_pos += 1
            if z <= z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
            continue

        # Sin posición abierta: evaluar entradas (mutuamente excluyentes)
        if d > min_disp and z < -z_entrada:
            entradas_largo.iloc[i] = True
            en_largo = True
            barras_en_pos = 0
        elif d > min_disp and z > z_entrada:
            entradas_corto.iloc[i] = True
            en_corto = True
            barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto