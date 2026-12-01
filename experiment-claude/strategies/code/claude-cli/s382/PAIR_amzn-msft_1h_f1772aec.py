import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "min_vol": (0.0005, 0.02, "float"),
    "hold_max": (10, 200, "int"),
}


def _calc_core(df_a, df_b, ventana):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (log_ratio - media) / desv.replace(0.0, np.nan)

    return log_ratio, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, min_vol, hold_max):
    log_ratio, media, desv, z = _calc_core(df_a, df_b, ventana)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media_movil"] = media
    out["desv_movil"] = desv
    out["z_score"] = z
    out["vol_suficiente"] = desv >= min_vol

    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, min_vol, hold_max):
    log_ratio, media, desv, z = _calc_core(df_a, df_b, ventana)

    n = len(z)
    index = df_a.index

    entradas_largo = pd.Series(False, index=index)
    salidas_largo = pd.Series(False, index=index)
    entradas_corto = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    z_vals = z.to_numpy()
    desv_vals = desv.to_numpy()

    estado = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        di = desv_vals[i]

        if np.isnan(zi) or np.isnan(di):
            continue

        vol_ok = di >= min_vol

        if estado == 0:
            if vol_ok and zi <= -umbral_z_entrada:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif vol_ok and zi >= umbral_z_entrada:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if abs(zi) <= umbral_z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if abs(zi) <= umbral_z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto