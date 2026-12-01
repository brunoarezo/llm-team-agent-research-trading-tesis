import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 120, "int"),
    "atr_n": (5, 30, "int"),
    "mult": (1.2, 3.0, "float"),
    "stop_atr": (1.0, 4.0, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, ma_n, atr_n, mult, stop_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(1)

    bar_range = high - low
    range_ratio = bar_range / atr_prev

    close_pos = (close - low) / bar_range.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["bar_range"] = bar_range
    out["range_ratio"] = range_ratio
    out["close_pos"] = close_pos
    out["uptrend"] = close > sma
    return out


def generate_signals(df, ma_n, atr_n, mult, stop_atr, hold_max):
    ind = indicators(df, ma_n, atr_n, mult, stop_atr, hold_max)
    close = df["close"]
    high = df["high"]

    uptrend = ind["uptrend"].fillna(False)
    expanded_range = ind["range_ratio"] > mult
    capitulation_close = ind["close_pos"] < 0.33

    entry_signal = (uptrend & expanded_range & capitulation_close).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    atr = ind["atr"]

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_bar_high = np.nan

    for i in range(n):
        if not in_position:
            if entry_signal.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close.iloc[i]
                entry_bar_high = high.iloc[i]
        else:
            bars_held = i - entry_idx
            current_atr = atr.iloc[entry_idx]
            stop_level = (
                entry_price - stop_atr * current_atr
                if not np.isnan(current_atr)
                else -np.inf
            )

            target_hit = close.iloc[i] > entry_bar_high
            stop_hit = close.iloc[i] < stop_level
            time_hit = bars_held >= hold_max

            if target_hit or stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_bar_high = np.nan

    return entries, exits