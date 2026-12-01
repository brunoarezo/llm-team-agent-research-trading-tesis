import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "act_window": (10, 60, "int"),
    "range_mult": (0.8, 2.5, "float"),
    "act_max": (0.4, 1.2, "float"),
    "ma_n": (10, 60, "int"),
}


def indicators(df, atr_n, act_window, range_mult, act_max, ma_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_range = high - low
    range_rel = bar_range / atr

    vol_median = volume.rolling(act_window, min_periods=act_window).median()
    act_rel = volume / vol_median

    close_pos = (close - low) / bar_range.replace(0, np.nan)

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["range_rel"] = range_rel
    out["act_rel"] = act_rel
    out["close_pos"] = close_pos
    out["ma"] = ma
    out["low"] = low
    out["high"] = high
    out["close"] = close
    return out


def generate_signals(df, atr_n, act_window, range_mult, act_max, ma_n):
    ind = indicators(df, atr_n, act_window, range_mult, act_max, ma_n)

    close = df["close"]
    low = df["low"]
    high = df["high"]

    atr = ind["atr"]
    range_rel = ind["range_rel"]
    act_rel = ind["act_rel"]
    close_pos = ind["close_pos"]
    ma = ind["ma"]

    bar_range = high - low
    valid_range = bar_range > 0

    long_condition = (
        (close_pos < 0.25)
        & (range_rel > range_mult)
        & (act_rel < act_max)
        & (close < ma)
        & valid_range
        & atr.notna()
        & ma.notna()
        & act_rel.notna()
    )

    entries = long_condition.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    entry_atr = np.nan
    hold_max = max(int(round(ma_n / 2)), 3)

    close_vals = close.values
    low_vals = low.values
    ma_vals = ma.values
    atr_vals = atr.values
    entries_vals = entries.values

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
                entry_low = low_vals[i]
                entry_atr = atr_vals[i]
        else:
            bars_held = i - entry_idx
            stop_level = entry_low - 1.0 * entry_atr if not np.isnan(entry_atr) else np.nan
            hit_ma = (not np.isnan(ma_vals[i])) and (close_vals[i] >= ma_vals[i])
            hit_stop = (not np.isnan(stop_level)) and (close_vals[i] < stop_level)
            hit_time = bars_held >= hold_max

            if hit_ma or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                entry_atr = np.nan

    return entries, exits