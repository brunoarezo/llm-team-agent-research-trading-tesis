import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dow_entry": (1, 3, "int"),
    "sma_n": (20, 150, "int"),
    "atr_n": (7, 28, "int"),
    "max_range_atr": (0.6, 2.5, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, dow_entry, sma_n, atr_n, max_range_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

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
    range_ratio = bar_range / atr

    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_target_dow = dow == dow_entry
    is_first_bar_of_day = df.index.to_series().dt.date != df.index.to_series().dt.date.shift(1)
    is_entry_bar = is_target_dow & is_first_bar_of_day

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["range_ratio"] = range_ratio
    out["dow"] = dow
    out["is_entry_bar"] = is_entry_bar.astype(int)
    out["above_sma"] = (close > sma).astype(int)
    return out


def generate_signals(df, dow_entry, sma_n, atr_n, max_range_atr, hold_bars):
    ind = indicators(df, dow_entry, sma_n, atr_n, max_range_atr, hold_bars)

    close = df["close"]
    sma = ind["sma"]
    range_ratio = ind["range_ratio"]
    is_entry_bar = ind["is_entry_bar"].astype(bool)

    structure_ok = close > sma
    volatility_ok = range_ratio <= max_range_atr

    raw_entry = is_entry_bar & structure_ok & volatility_ok
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    raw_entry_arr = raw_entry.to_numpy()

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if bars_in_position >= hold_bars:
                exits[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_position = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits