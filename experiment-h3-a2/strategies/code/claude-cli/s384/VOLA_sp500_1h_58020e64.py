import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 40, "int"),
    "trend_len": (30, 100, "int"),
    "atr_len": (7, 30, "int"),
    "dev_mult": (1.0, 3.5, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, ma_len, trend_len, atr_len, dev_mult, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(ma_len).mean()
    sma_trend = close.rolling(trend_len).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    capitulation_threshold = sma_fast - dev_mult * atr
    structure_up = sma_fast - sma_trend
    down_bar = (close - open_)

    out = pd.DataFrame(
        {
            "sma_fast": sma_fast,
            "sma_trend": sma_trend,
            "atr": atr,
            "capitulation_threshold": capitulation_threshold,
            "structure_up": structure_up,
            "down_bar": down_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_len, trend_len, atr_len, dev_mult, hold_max):
    ind = indicators(df, ma_len, trend_len, atr_len, dev_mult, hold_max)
    close = df["close"]
    open_ = df["open"]

    sma_fast_prev = ind["sma_fast"].shift(1)
    sma_trend_prev = ind["sma_trend"].shift(1)
    threshold_prev = ind["capitulation_threshold"].shift(1)
    close_prev = close.shift(1)
    open_prev = open_.shift(1)

    capitulation = close_prev < threshold_prev
    structure_intact = sma_fast_prev > sma_trend_prev
    sell_off_bar = close_prev < open_prev

    valid = sma_fast_prev.notna() & sma_trend_prev.notna() & threshold_prev.notna()

    entries = capitulation & structure_intact & sell_off_bar & valid
    entries = entries.fillna(False)

    back_to_mean = close >= ind["sma_fast"]
    regime_broken = ind["sma_fast"] < ind["sma_trend"]

    exits_signal = (back_to_mean | regime_broken).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    exits_signal_arr = exits_signal.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if exits_signal_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits