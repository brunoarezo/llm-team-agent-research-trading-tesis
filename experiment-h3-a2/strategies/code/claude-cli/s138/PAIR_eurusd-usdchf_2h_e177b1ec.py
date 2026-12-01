import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "min_percentil_vol": (5, 60, "int"),
    "hold_max": (5, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, min_percentil_vol, hold_max):
    close_a = df_a["close"]
    close_b_inv = 1.0 / df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b_inv)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (log_ratio - media) / desv

    percentil_vol = desv.rolling(window=250, min_periods=250).rank(pct=True) * 100.0

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["percentil_vol"] = percentil_vol

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, min_percentil_vol, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, min_percentil_vol, hold_max)

    z_prev = ind["z"].shift(1)
    vol_pct_prev = ind["percentil_vol"].shift(1)

    valido = z_prev.notna() & vol_pct_prev.notna()
    vol_suficiente = vol_pct_prev >= min_percentil_vol

    entradas_largo = valido & vol_suficiente & (z_prev <= -umbral_z)
    entradas_corto = valido & vol_suficiente & (z_prev >= umbral_z)

    # Exclusividad estricta entre entradas
    solapadas = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solapadas
    entradas_corto = entradas_corto & ~solapadas

    salidas_por_reversion = valido & (z_prev.abs() <= umbral_salida)

    n = len(df_a)
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salida_reversion_arr = salidas_por_reversion.to_numpy()

    salidas_largo = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        if posicion == 1:
            barras_en_posicion += 1
            if salida_reversion_arr[i] or barras_en_posicion >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if salida_reversion_arr[i] or barras_en_posicion >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

        if posicion == 0:
            if entradas_largo_arr[i]:
                posicion = 1
                barras_en_posicion = 0
            elif entradas_corto_arr[i]:
                posicion = -1
                barras_en_posicion = 0

    salidas_largo = pd.Series(salidas_largo, index=df_a.index)
    salidas_corto = pd.Series(salidas_corto, index=df_a.index)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto