import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)
    media = log_spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_spread.rolling(window=ventana, min_periods=ventana).std()

    z = (log_spread - media) / desv

    vol_media = desv.rolling(window=200, min_periods=1).mean()

    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = log_spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_min_ref"] = vol_media

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max)
    z = ind["z"]
    desv = ind["desv"]
    vol_min_ref = ind["vol_min_ref"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    vol_ok = desv > vol_min_ref

    z_vals = z.values
    vol_ok_vals = vol_ok.values

    pos = 0  # 0: sin posicion, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        oki = vol_ok_vals[i]

        if np.isnan(zi):
            continue

        if pos == 0:
            if oki and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                pos = 1
                barras_en_pos = 0
            elif oki and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                pos = -1
                barras_en_pos = 0
        elif pos == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or zi < -umbral_stop or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                pos = 0
                barras_en_pos = 0
        elif pos == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or zi > umbral_stop or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                pos = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto