import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "med_n": (30, 150, "int"),
    "z_in": (1.5, 3.5, "float"),
    "z_out": (0.2, 1.2, "float"),
    "vol_floor": (10.0, 60.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _residual(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    log_a = log_a - log_a.iloc[0]
    log_b = log_b - log_b.iloc[0]
    return log_a + log_b


def indicators(df_a, df_b, med_n, z_in, z_out, vol_floor, hold_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    r = _residual(df_a, df_b)

    med = r.rolling(window=med_n, min_periods=med_n).median()
    abs_dev = (r - med).abs()
    mad = abs_dev.rolling(window=med_n, min_periods=med_n).median()
    mad_scaled = 1.4826 * mad

    z = (r - med) / mad_scaled.replace(0.0, np.nan)

    # percentil de la volatilidad (mad_scaled) sobre las ultimas 500 barras cerradas
    vol_pct = mad_scaled.rolling(window=500, min_periods=med_n).rank(pct=True) * 100.0

    out = pd.DataFrame(index=idx)
    out["residual"] = r
    out["mediana"] = med
    out["mad_scaled"] = mad_scaled
    out["z"] = z
    out["vol_percentil"] = vol_pct
    return out


def generate_signals(df_a, df_b, med_n, z_in, z_out, vol_floor, hold_max):
    ind = indicators(df_a, df_b, med_n, z_in, z_out, vol_floor, hold_max)
    idx = ind.index

    z = ind["z"]
    vol_pct = ind["vol_percentil"]

    valid = z.notna() & vol_pct.notna()
    vol_ok = vol_pct >= vol_floor

    raw_long_entry = valid & vol_ok & (z <= -z_in)
    raw_short_entry = valid & vol_ok & (z >= z_in)
    exit_cond = z.notna() & (z.abs() <= z_out)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    exit_vals = exit_cond.values
    long_entry_vals = raw_long_entry.values
    short_entry_vals = raw_short_entry.values

    for i in range(len(idx)):
        if position == 0:
            if long_entry_vals[i]:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif short_entry_vals[i]:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_vals[i] or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto