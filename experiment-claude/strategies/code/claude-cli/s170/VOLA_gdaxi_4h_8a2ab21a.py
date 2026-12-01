import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "don_n": (5, 40, "int"),
    "exp_mult": (1.0, 3.0, "float"),
    "stop_atr": (1.0, 5.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, atr_n, don_n, exp_mult, stop_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = high - low
    atr = tr.rolling(atr_n).mean()
    atr_prev = atr.shift(1)

    don_high_prev = high.rolling(don_n).max().shift(1)
    don_low_prev = low.rolling(don_n).min().shift(1)

    range_bar = (high - low).replace(0, np.nan)
    close_pos_high = high - 0.30 * range_bar

    expansion_ratio = tr / atr_prev

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["don_high_prev"] = don_high_prev
    out["don_low_prev"] = don_low_prev
    out["close_pos_high_threshold"] = close_pos_high
    out["expansion_ratio"] = expansion_ratio
    return out


def generate_signals(df, atr_n, don_n, exp_mult, stop_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, atr_n, don_n, exp_mult, stop_atr, hold_max)

    tr = ind["tr"]
    atr_prev = ind["atr_prev"]
    don_high_prev = ind["don_high_prev"]
    don_low_prev = ind["don_low_prev"]
    close_pos_high_threshold = ind["close_pos_high_threshold"]

    cond_expansion = tr > (exp_mult * atr_prev)
    cond_breakout = close > don_high_prev
    cond_close_top = close > close_pos_high_threshold

    entries = (cond_expansion & cond_breakout & cond_close_top).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_close = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    entries_arr = entries.values
    close_arr = close.values
    don_low_prev_arr = don_low_prev.values
    atr_prev_arr = atr_prev.values

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            stop_level = entry_close - stop_atr * entry_atr
            channel_stop = don_low_prev_arr[i]

            stop_hit = (not np.isnan(stop_level)) and (close_arr[i] < stop_level)
            channel_hit = (not np.isnan(channel_stop)) and (close_arr[i] < channel_stop)
            time_hit = bars_in_trade >= hold_max

            if stop_hit or channel_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                entry_close = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_close = close_arr[i]
            entry_atr = atr_prev_arr[i]
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits