import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "min_vol_pct": (0.05, 0.6, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, min_vol_pct, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (log_ratio - media) / desv

    vol_pctile = desv.rolling(window=500, min_periods=ventana).rank(pct=True)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_pctile"] = vol_pctile
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, min_vol_pct, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, min_vol_pct, hold_max)

    z = ind["z"]
    vol_pctile = ind["vol_pctile"]

    valid = z.notna() & vol_pctile.notna()
    amplitud_ok = vol_pctile >= min_vol_pct

    cheap = valid & amplitud_ok & (z <= -entry_z)
    expensive = valid & amplitud_ok & (z >= entry_z)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values
    valid_vals = valid.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            if position != 0:
                bars_in_pos += 1
            continue

        zi = z_vals[i]

        if position == 0:
            if cheap_vals[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif expensive_vals[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) <= exit_z or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) <= exit_z or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto