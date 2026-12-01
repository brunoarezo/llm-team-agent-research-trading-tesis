import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "exp_mult": (1.2, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, atr_n, exp_mult, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    bar_range = high - low
    bar_return = close - df["open"]
    close_pos = (close - low) / bar_range.replace(0, np.nan)

    expanded = bar_range > (exp_mult * atr)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["bar_return"] = bar_return
    out["close_pos"] = close_pos
    out["expanded_range"] = expanded.astype(float)

    return out


def generate_signals(df, atr_n, exp_mult, hold_bars, stop_atr):
    ind = indicators(df, atr_n, exp_mult, hold_bars, stop_atr)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    atr = ind["atr"]
    bar_range = ind["bar_range"]
    bar_return = ind["bar_return"]
    close_pos = ind["close_pos"]
    expanded = ind["expanded_range"] > 0.5

    negative_bar = bar_return < 0
    strong_close = close_pos > 0.66

    entry_signal = expanded & negative_bar & strong_close & atr.notna() & bar_range.notna()

    entries = entry_signal.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_high = np.full(n, np.nan)
    entry_low = np.full(n, np.nan)
    entry_atr = np.full(n, np.nan)
    bars_in_trade = np.zeros(n, dtype=int)

    in_position = False
    cur_entry_high = np.nan
    cur_entry_low = np.nan
    cur_entry_atr = np.nan
    cur_hold = 0

    close_vals = close.values
    high_vals = high.values
    low_vals = low.values
    entries_vals = entries.values
    atr_vals = atr.values

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            cur_hold += 1
            stop_level = cur_entry_low - stop_atr * cur_entry_atr
            hit_target = close_vals[i] > cur_entry_high
            hit_stop = close_vals[i] < stop_level
            hit_time = cur_hold >= hold_bars

            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                cur_entry_high = np.nan
                cur_entry_low = np.nan
                cur_entry_atr = np.nan
                cur_hold = 0

        if (not in_position) and entries_vals[i]:
            in_position = True
            cur_entry_high = high_vals[i]
            cur_entry_low = low_vals[i]
            cur_entry_atr = atr_vals[i]
            cur_hold = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits