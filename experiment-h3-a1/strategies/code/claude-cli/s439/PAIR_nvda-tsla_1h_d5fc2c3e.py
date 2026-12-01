import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 0.8, "float"),
    "vol_mult": (1.1, 2.5, "float"),
    "max_hold": (5, 25, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, vol_mult, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    mean = log_ratio.rolling(window=lookback, min_periods=lookback).mean()
    std = log_ratio.rolling(window=lookback, min_periods=lookback).std()

    z = (log_ratio - mean) / std.replace(0.0, np.nan)

    vol_a_median = df_a["volume"].rolling(window=lookback, min_periods=lookback).median()
    vol_b_median = df_b["volume"].rolling(window=lookback, min_periods=lookback).median()

    vol_a_ratio = df_a["volume"] / vol_a_median.replace(0.0, np.nan)
    vol_b_ratio = df_b["volume"] / vol_b_median.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["vol_a_ratio"] = vol_a_ratio
    out["vol_b_ratio"] = vol_b_ratio

    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, vol_mult, max_hold):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, vol_mult, max_hold)
    z = ind["z"]
    vol_a_ratio = ind["vol_a_ratio"]
    vol_b_ratio = ind["vol_b_ratio"]

    valid = z.notna() & vol_a_ratio.notna() & vol_b_ratio.notna()

    # Spread BARATO: z <= -z_entry y actividad de tics de la pata caída (A) elevada
    long_entry_cond = valid & (z <= -z_entry) & (vol_a_ratio >= vol_mult)

    # Spread CARO: z >= +z_entry y actividad de tics de la pata caída (B) elevada
    short_entry_cond = valid & (z >= z_entry) & (vol_b_ratio >= vol_mult)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    z_vals = z.values
    long_cond_vals = long_entry_cond.values
    short_cond_vals = short_entry_cond.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        zi_valid = not math.isnan(zi) if zi is not None else False
        try:
            zi_valid = not np.isnan(zi)
        except TypeError:
            zi_valid = False

        if position == 0:
            if long_cond_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif short_cond_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            do_exit = False
            if zi_valid and zi >= -z_exit:
                do_exit = True
            elif bars_in_pos >= max_hold:
                do_exit = True
            if do_exit:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            do_exit = False
            if zi_valid and zi <= z_exit:
                do_exit = True
            elif bars_in_pos >= max_hold:
                do_exit = True
            if do_exit:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short