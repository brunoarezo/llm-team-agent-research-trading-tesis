import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "max_barras": (3, 30, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    r = np.log(close_a) - np.log(close_b)

    media = r.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    desv = r.rolling(window=ventana, min_periods=ventana).std().shift(1)

    z = (r - media) / desv
    z = z.where(desv > 0, np.nan)

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, max_barras)
    z = ind["z"]

    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values
    idx = ind.index

    for i in range(len(idx)):
        zi = z_vals[i]

        if not np.isnan(zi):
            if en_largo:
                barras_en_pos += 1
                if abs(zi) < umbral_salida or barras_en_pos >= max_barras:
                    salidas_largo.iloc[i] = True
                    en_largo = False
                    barras_en_pos = 0
            elif en_corto:
                barras_en_pos += 1
                if abs(zi) < umbral_salida or barras_en_pos >= max_barras:
                    salidas_corto.iloc[i] = True
                    en_corto = False
                    barras_en_pos = 0

            if not en_largo and not en_corto:
                if zi < -umbral_z:
                    entradas_largo.iloc[i] = True
                    en_largo = True
                    barras_en_pos = 0
                elif zi > umbral_z:
                    entradas_corto.iloc[i] = True
                    en_corto = True
                    barras_en_pos = 0
        else:
            if en_largo:
                barras_en_pos += 1
                if barras_en_pos >= max_barras:
                    salidas_largo.iloc[i] = True
                    en_largo = False
                    barras_en_pos = 0
            elif en_corto:
                barras_en_pos += 1
                if barras_en_pos >= max_barras:
                    salidas_corto.iloc[i] = True
                    en_corto = False
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto