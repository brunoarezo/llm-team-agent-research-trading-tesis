import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (10, 80, "int"),
    "ventana_atr": (5, 40, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df_a, df_b, ventana_z, ventana_atr, z_entrada, z_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    log_ratio = np.log(a["close"] / b["close"])

    # Residuo: desplazamiento de una sola barra del propio cociente,
    # acumulado solo dentro de la ventana corta ventana_z (no una media móvil
    # de nivel, sino la suma de incrementos recientes del log-cociente).
    delta_log_ratio = log_ratio.diff()
    residuo = delta_log_ratio.rolling(window=ventana_z, min_periods=ventana_z).sum()

    # Normalización por volatilidad de RANGOS verdaderos de las dos patas,
    # relativos al precio de cada pata (ATR% de A + ATR% de B), no por la
    # desviación del residuo.
    tr_a = _true_range(a)
    tr_b = _true_range(b)
    atr_a_pct = tr_a.rolling(window=ventana_atr, min_periods=ventana_atr).mean() / a["close"]
    atr_b_pct = tr_b.rolling(window=ventana_atr, min_periods=ventana_atr).mean() / b["close"]
    vol_norm = atr_a_pct + atr_b_pct

    z = residuo / vol_norm.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["delta_log_ratio"] = delta_log_ratio
    out["residuo"] = residuo
    out["atr_a_pct"] = atr_a_pct
    out["atr_b_pct"] = atr_b_pct
    out["vol_norm"] = vol_norm
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana_z, ventana_atr, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_z, ventana_atr, z_entrada, z_salida, hold_max)
    z = ind["z"]
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    n = len(z_vals)

    estado = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if estado == 1:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
            elif estado == -1:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0
            continue

        if estado == 0:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if abs(zi) <= z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if abs(zi) <= z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto