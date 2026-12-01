import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "act_max": (1.2, 3.0, "float"),
    "hold_max": (4, 48, "int"),
}


def indicators(df_a, df_b, z_win, z_entry, z_exit, act_max, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]
    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    spread = np.log(close_a) - np.log(close_b)
    mean = spread.rolling(z_win, min_periods=z_win).mean()
    std = spread.rolling(z_win, min_periods=z_win).std()
    z = (spread - mean) / std.replace(0, np.nan)

    vol_a_sma = vol_a.rolling(z_win, min_periods=z_win).mean()
    vol_b_sma = vol_b.rolling(z_win, min_periods=z_win).mean()

    rel_act_a = vol_a / vol_a_sma.replace(0, np.nan)
    rel_act_b = vol_b / vol_b_sma.replace(0, np.nan)

    act_ratio = rel_act_a / rel_act_b.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["rel_act_a"] = rel_act_a
    out["rel_act_b"] = rel_act_b
    out["act_ratio"] = act_ratio
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, act_max, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, act_max, hold_max)
    z = ind["z"]
    act_ratio = ind["act_ratio"]

    n = len(df_a)
    long_entry = pd.Series(False, index=df_a.index)
    long_exit = pd.Series(False, index=df_a.index)
    short_entry = pd.Series(False, index=df_a.index)
    short_exit = pd.Series(False, index=df_a.index)

    valid = z.notna() & act_ratio.notna()

    raw_long_cond = valid & (z < -z_entry) & (act_ratio < act_max)
    raw_short_cond = valid & (z > z_entry) & (act_ratio > (1.0 / act_max))

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = z.values
    long_cond_vals = raw_long_cond.values
    short_cond_vals = raw_short_cond.values
    valid_vals = valid.values

    long_entry_vals = np.zeros(n, dtype=bool)
    long_exit_vals = np.zeros(n, dtype=bool)
    short_entry_vals = np.zeros(n, dtype=bool)
    short_exit_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            if position != 0:
                bars_in_pos += 1
            continue

        zi = z_vals[i]

        if position == 0:
            if long_cond_vals[i] and not short_cond_vals[i]:
                long_entry_vals[i] = True
                position = 1
                bars_in_pos = 0
            elif short_cond_vals[i] and not long_cond_vals[i]:
                short_entry_vals[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max:
                long_exit_vals[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max:
                short_exit_vals[i] = True
                position = 0
                bars_in_pos = 0

    long_entry = pd.Series(long_entry_vals, index=df_a.index)
    long_exit = pd.Series(long_exit_vals, index=df_a.index)
    short_entry = pd.Series(short_entry_vals, index=df_a.index)
    short_exit = pd.Series(short_exit_vals, index=df_a.index)

    return long_entry, long_exit, short_entry, short_exit