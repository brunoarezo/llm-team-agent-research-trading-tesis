import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "hold_max": (10, 150, "int"),
}


def _zscore(df_a, df_b, ventana):
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (log_ratio - media) / desviacion.replace(0, np.nan)
    return log_ratio, media, desviacion, z


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max):
    log_ratio, media, desviacion, z = _zscore(df_a, df_b, ventana)
    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max):
    _, _, _, z = _zscore(df_a, df_b, ventana)

    z_prev = z.shift(1)

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z_prev.values
    idx = df_a.index

    for i in range(len(idx)):
        zv = z_vals[i]

        if np.isnan(zv):
            if en_largo:
                barras_en_pos += 1
            if en_corto:
                barras_en_pos += 1
            continue

        if en_largo:
            barras_en_pos += 1
            salir = (zv >= -z_salida) or (zv <= -z_stop) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = (zv <= z_salida) or (zv >= z_stop) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if zv <= -z_entrada:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif zv >= z_entrada:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto