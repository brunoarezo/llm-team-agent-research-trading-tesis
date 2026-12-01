import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 50, "int"),
    "range_mult": (1.0, 4.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_max": (4, 24, "int"),
}


def indicators(df, ma_n, range_mult, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_range = high - low
    range_atr_ratio = bar_range / atr.replace(0, np.nan)

    hour = pd.Series(df.index.hour, index=df.index)
    is_us_close_bar = hour.isin([21, 22])
    is_eu_open_bar = hour.isin([7, 8])
    above_ma = close > ma

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_atr_ratio"] = range_atr_ratio
    out["hour"] = hour
    out["is_us_close_bar"] = is_us_close_bar.astype(int)
    out["is_eu_open_bar"] = is_eu_open_bar.astype(int)
    out["above_ma"] = above_ma.astype(int)
    return out


def generate_signals(df, ma_n, range_mult, atr_n, hold_max):
    ind = indicators(df, ma_n, range_mult, atr_n, hold_max)

    is_us_close_bar = ind["is_us_close_bar"].astype(bool)
    is_eu_open_bar = ind["is_eu_open_bar"].astype(bool)
    above_ma = ind["above_ma"].astype(bool)
    range_ok = ind["range_atr_ratio"] <= range_mult
    ready = ind["ma"].notna() & ind["atr"].notna()

    entry_signal = is_us_close_bar & above_ma & range_ok & ready

    n = len(df)
    entries_list = [False] * n
    exits_list = [False] * n

    in_position = False
    entry_i = -1

    entry_signal_vals = entry_signal.values
    eu_open_vals = is_eu_open_bar.values

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                entries_list[i] = True
                in_position = True
                entry_i = i
        else:
            bars_held = i - entry_i
            if eu_open_vals[i] or bars_held >= hold_max:
                exits_list[i] = True
                in_position = False
                entry_i = -1

    entries = pd.Series(entries_list, index=df.index)
    exits = pd.Series(exits_list, index=df.index)
    return entries, exits