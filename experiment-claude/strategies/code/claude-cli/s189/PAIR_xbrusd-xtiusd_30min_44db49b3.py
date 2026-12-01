import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_acumulacion": (2, 20, "int"),
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.5, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _calcular_d(df_a, df_b, k_acumulacion):
    ret_a = np.log(df_a["close"] / df_a["close"].shift(1))
    ret_b = np.log(df_b["close"] / df_b["close"].shift(1))
    r = ret_a - ret_b
    d = r.rolling(window=k_acumulacion, min_periods=k_acumulacion).sum()
    return d


def indicators(df_a, df_b, k_acumulacion, ventana, umbral_entrada, umbral_salida, hold_max):
    d = _calcular_d(df_a, df_b, k_acumulacion)
    media = d.rolling(window=ventana, min_periods=ventana).mean()
    desv = d.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    desv_segura = desv.replace(0, np.nan)
    z = (d - media) / desv_segura

    out = pd.DataFrame(index=df_a.index)
    out["d"] = d
    out["media_d"] = media
    out["desv_d"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, k_acumulacion, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, k_acumulacion, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            if estado != 0:
                barras_en_pos += 1
            continue

        if estado == 0:
            if zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if zi >= -umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if zi <= umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto