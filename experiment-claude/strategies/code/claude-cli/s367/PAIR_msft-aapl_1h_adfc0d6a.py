import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_corte": (3.0, 6.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _zscore(df_a, df_b, ventana):
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (log_ratio - media) / desv
    # desplazar una barra: solo información cerrada
    z = z.shift(1)
    log_ratio_shift = log_ratio.shift(1)
    media_shift = media.shift(1)
    desv_shift = desv.shift(1)
    return log_ratio_shift, media_shift, desv_shift, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_corte, hold_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    log_ratio, media, desv, z = _zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["media_ratio"] = media
    out["desv_ratio"] = desv
    out["z"] = z
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    out["umbral_corte"] = umbral_corte
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_corte, hold_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    _, _, _, z = _zscore(df_a, df_b, ventana)

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi <= -umbral_entrada and abs(zi) <= umbral_corte:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi >= umbral_entrada and abs(zi) <= umbral_corte:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False

            if abs(zi) <= umbral_salida:
                salir = True
            elif posicion == 1 and zi <= -umbral_corte:
                salir = True
            elif posicion == -1 and zi >= umbral_corte:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto