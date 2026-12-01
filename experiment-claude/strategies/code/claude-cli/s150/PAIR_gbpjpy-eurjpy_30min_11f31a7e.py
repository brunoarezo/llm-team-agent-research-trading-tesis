import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "vol_mult": (1.1, 3.0, "float"),
    "vol_lookback": (50, 200, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, vol_mult, vol_lookback, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a / close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desvio = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desvio

    vol_total = df_a["volume"].fillna(0) + df_b["volume"].fillna(0)
    vol_media = vol_total.rolling(window=vol_lookback, min_periods=vol_lookback).mean()
    vol_ratio = vol_total / vol_media

    # Se evalúan con la barra previa cerrada (sin usar la barra actual en formación)
    z_prev = z.shift(1)
    vol_ratio_prev = vol_ratio.shift(1)
    impulso = vol_ratio_prev >= vol_mult

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    out["vol_total"] = vol_total
    out["vol_media"] = vol_media
    out["vol_ratio"] = vol_ratio
    out["z_prev"] = z_prev
    out["vol_ratio_prev"] = vol_ratio_prev
    out["impulso"] = impulso
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, vol_mult, vol_lookback, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, vol_mult, vol_lookback, hold_max)
    z = ind["z"]
    z_prev = ind["z_prev"]
    impulso = ind["impulso"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    impulso_vals = impulso.values
    valid = ~np.isnan(z_vals)

    entrada_largo_cruda = valid & (z_vals < -umbral_z) & (impulso_vals == True)
    entrada_corto_cruda = valid & (z_vals > umbral_z) & (impulso_vals == True)

    salida_largo_cruda = valid & (z_vals >= 0)
    salida_corto_cruda = valid & (z_vals <= 0)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 0:
            if entrada_largo_cruda[i]:
                ent_l[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entrada_corto_cruda[i]:
                ent_c[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if salida_largo_cruda[i] or barras_en_pos >= hold_max:
                sal_l[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if salida_corto_cruda[i] or barras_en_pos >= hold_max:
                sal_c[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto