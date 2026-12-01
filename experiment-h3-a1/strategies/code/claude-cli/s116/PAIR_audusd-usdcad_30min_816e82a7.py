import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_window": (15, 120, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.2, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max):
    log_a = np.log(df_a["close"])
    log_b = -np.log(df_b["close"])

    mean_a = log_a.rolling(z_window).mean()
    std_a = log_a.rolling(z_window).std()
    mean_b = log_b.rolling(z_window).mean()
    std_b = log_b.rolling(z_window).std()

    z_a = (log_a - mean_a) / std_a
    z_b = (log_b - mean_b) / std_b

    spread = z_a - z_b

    vol_med_a = df_a["volume"].rolling(z_window).median()
    vol_med_b = df_b["volume"].rolling(z_window).median()
    active = (df_a["volume"] > vol_med_a) & (df_b["volume"] > vol_med_b)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread"] = spread
    out["spread_prev"] = spread.shift(1)
    out["active"] = active
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max)
    spread = ind["spread"]
    spread_prev = ind["spread_prev"]
    active = ind["active"].fillna(False)

    valid = spread.notna() & spread_prev.notna()

    cross_down = (spread < -z_entry) & (spread_prev >= -z_entry)
    cross_up = (spread > z_entry) & (spread_prev <= z_entry)

    raw_long_entry = valid & active & cross_down
    raw_short_entry = valid & active & cross_up

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    spread_vals = spread.values
    long_entry_vals = raw_long_entry.values
    short_entry_vals = raw_short_entry.values
    valid_vals = valid.values

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_trade = 0

    for i in range(n):
        s = spread_vals[i]
        is_valid = valid_vals[i]

        if position == 0:
            if long_entry_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif short_entry_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            do_exit = False
            if is_valid and not math.isnan(s):
                if abs(s) <= z_exit:
                    do_exit = True
            if bars_in_trade >= hold_max:
                do_exit = True

            if do_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short