import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),
    "sma_filter": (10, 100, "int"),
    "hold_bars": (2, 20, "int"),
    "stop_atr": (0.5, 5.0, "float"),
}


def indicators(df, entry_dow, sma_filter, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_filter).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    is_target_dow = (dow == float(entry_dow)).astype(float)
    close_above_sma = (close - sma)

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "dow": dow,
            "is_target_dow": is_target_dow,
            "close_minus_sma": close_above_sma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_dow, sma_filter, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_filter).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    dow = df.index.dayofweek

    valid = sma.notna() & atr.notna()
    raw_entry = (dow == entry_dow) & (close > sma) & valid

    n = len(df)
    close_vals = close.values
    atr_vals = atr.values
    entry_vals = raw_entry.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            stop_level = entry_price - stop_atr * entry_atr
            hit_stop = close_vals[i] < stop_level
            hit_time = bars_held >= hold_bars
            if hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False

        if (not in_position) and entry_vals[i]:
            entries_arr[i] = True
            in_position = True
            entry_price = close_vals[i]
            entry_atr = atr_vals[i]
            bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits