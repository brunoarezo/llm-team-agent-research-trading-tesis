import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "k_entrada": (1.0, 4.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df_a, df_b, ventana, k_entrada, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    ratio = close_a / close_b

    mediana = ratio.rolling(window=ventana, min_periods=ventana).median()
    q75 = ratio.rolling(window=ventana, min_periods=ventana).quantile(0.75)
    q25 = ratio.rolling(window=ventana, min_periods=ventana).quantile(0.25)
    iqr = (q75 - q25).replace(0.0, np.nan)

    z = (ratio - mediana) / iqr

    out = pd.DataFrame(index=idx)
    out["ratio"] = ratio
    out["mediana"] = mediana
    out["q25"] = q25
    out["q75"] = q75
    out["iqr"] = iqr
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, k_entrada, hold_max):
    ind = indicators(df_a, df_b, ventana, k_entrada, hold_max)
    z = ind["z"]
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    z_prev = np.roll(z_vals, 1)
    z_prev[0] = np.nan

    position = 0  # 0 flat, 1 largo spread, -1 corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        zp = z_prev[i]

        if math.isnan(zi):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if zi <= -k_entrada:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi >= k_entrada:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            crossed_zero = (not math.isnan(zp)) and (zp < 0) and (zi >= 0)
            if crossed_zero or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            crossed_zero = (not math.isnan(zp)) and (zp > 0) and (zi <= 0)
            if crossed_zero or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto