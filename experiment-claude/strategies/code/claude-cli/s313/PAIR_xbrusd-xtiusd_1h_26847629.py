import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "lead_bars": (2, 10, "int"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max, lead_bars):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    mean = spread.rolling(window=z_window, min_periods=z_window).mean()
    std = spread.rolling(window=z_window, min_periods=z_window).std()
    z = (spread - mean) / std

    lead_bars_int = int(lead_bars)
    ret_a = log_a - log_a.shift(lead_bars_int)
    ret_b = log_b - log_b.shift(lead_bars_int)
    lead_diff = ret_a - ret_b

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = z
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["lead_diff"] = lead_diff
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, hold_max, lead_bars):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max, lead_bars)
    z = ind["zscore"]
    lead_diff = ind["lead_diff"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valid = z.notna() & lead_diff.notna()

    long_cond = valid & (z < -z_entry) & (lead_diff < 0)
    short_cond = valid & (z > z_entry) & (lead_diff > 0)

    exit_long_z = valid & (z >= -z_exit)
    exit_short_z = valid & (z <= z_exit)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = z.values
    lead_vals = lead_diff.values
    valid_vals = valid.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            continue

        if position == 1:
            bars_in_pos += 1
            if z_vals[i] >= -z_exit or bars_in_pos >= hold_max:
                sl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if z_vals[i] <= z_exit or bars_in_pos >= hold_max:
                sc[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if z_vals[i] < -z_entry and lead_vals[i] < 0:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif z_vals[i] > z_entry and lead_vals[i] > 0:
                ec[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto