import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "move_bars": (5, 60, "int"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, move_bars, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    mean = log_ratio.rolling(window=z_window, min_periods=z_window).mean()
    std = log_ratio.rolling(window=z_window, min_periods=z_window).std()

    zscore = (log_ratio - mean) / std.replace(0, np.nan)

    ret_a = close_a.pct_change(periods=move_bars)
    ret_b = close_b.pct_change(periods=move_bars)
    move_diff = ret_a - ret_b

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["move_diff"] = move_diff

    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, move_bars, hold_max):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, move_bars, hold_max)

    zscore = ind["zscore"]
    move_diff = ind["move_diff"]

    valid = zscore.notna() & move_diff.notna()

    cheap_spread = valid & (zscore < -z_entry) & (move_diff < 0)
    expensive_spread = valid & (zscore > z_entry) & (move_diff > 0)

    entries_long = cheap_spread & (~expensive_spread)
    entries_short = expensive_spread & (~cheap_spread)

    exit_condition = valid & (zscore.abs() < z_exit)

    bars_since_entry = pd.Series(np.nan, index=zscore.index)
    last_entry_idx = None
    bars_list = []
    for i in range(len(zscore.index)):
        if entries_long.iloc[i] or entries_short.iloc[i]:
            last_entry_idx = i
        if last_entry_idx is None:
            bars_list.append(np.nan)
        else:
            bars_list.append(i - last_entry_idx)
    bars_since_entry = pd.Series(bars_list, index=zscore.index)

    hold_exceeded = bars_since_entry >= hold_max

    exits_long = exit_condition | hold_exceeded
    exits_short = exit_condition | hold_exceeded

    entries_long = entries_long.fillna(False)
    entries_short = entries_short.fillna(False)
    exits_long = exits_long.fillna(False)
    exits_short = exits_short.fillna(False)

    exits_long = exits_long & (~entries_long)
    exits_short = exits_short & (~entries_short)

    return entries_long, exits_long, entries_short, exits_short