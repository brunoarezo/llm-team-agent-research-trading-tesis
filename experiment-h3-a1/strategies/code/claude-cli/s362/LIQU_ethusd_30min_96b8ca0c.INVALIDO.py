import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_window": (10, 60, "int"),
    "drop_mult": (1.5, 4.0, "float"),
    "act_mult": (1.5, 4.0, "float"),
    "hold_max": (4, 40, "int"),
    "stop_mult": (1.5, 5.0, "float"),
}


def indicators(df, atr_window, drop_mult, act_mult, hold_max, stop_mult):
    eps = 1e-12

    bar_ret = df["close"] / df["open"] - 1.0

    ret_cc = df["close"].pct_change()
    ret_std = ret_cc.rolling(atr_window, min_periods=atr_window).std().shift(1)

    vol_avg = df["volume"].rolling(atr_window, min_periods=atr_window).mean().shift(1)

    close_pos = (df["close"] - df["low"]) / (df["high"] - df["low"] + eps)

    drop_threshold = -drop_mult * ret_std
    act_threshold = act_mult * vol_avg

    out = pd.DataFrame(index=df.index)
    out["bar_ret"] = bar_ret
    out["ret_std"] = ret_std
    out["vol_avg"] = vol_avg
    out["close_pos"] = close_pos
    out["drop_threshold"] = drop_threshold
    out["act_threshold"] = act_threshold
    out["is_crash_bar"] = (bar_ret < drop_threshold) & (df["volume"] > act_threshold) & (close_pos < 0.5)

    return out


def generate_signals(df, atr_window, drop_mult, act_mult, hold_max, stop_mult):
    ind = indicators(df, atr_window, drop_mult, act_mult, hold_max, stop_mult)

    is_crash_bar = ind["is_crash_bar"].fillna(False)
    ret_std = ind["ret_std"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    crash_valid = is_crash_bar.to_numpy() & ret_std.notna().to_numpy()
    open_arr = df["open"].to_numpy(dtype=float)
    close_arr = df["close"].to_numpy(dtype=float)
    ret_std_arr = ret_std.to_numpy(dtype=float)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    crash_bar_open = np.nan
    crash_bar_std = np.nan

    for i in range(n):
        if not in_position:
            # Check if previous bar (i-1) was a crash bar -> enter at open of i
            if i >= 1 and crash_valid[i - 1]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = open_arr[i]
                crash_bar_open = open_arr[i - 1]
                crash_bar_std = ret_std_arr[i - 1]
        else:
            bars_held = i - entry_idx
            stop_level = entry_price - stop_mult * crash_bar_std
            cond_recover = close_arr[i] > crash_bar_open
            cond_hold = bars_held >= hold_max
            cond_stop = close_arr[i] < stop_level

            if cond_recover or cond_hold or cond_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                crash_bar_open = np.nan
                crash_bar_std = np.nan

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits