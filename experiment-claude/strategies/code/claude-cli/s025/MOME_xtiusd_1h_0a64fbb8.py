import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 40, "int"),
    "vol_mult": (1.2, 3.0, "float"),
    "atr_period": (10, 40, "int"),
    "exit_ma_period": (6, 24, "int"),
    "trail_mult": (1.0, 4.0, "float"),
}


def indicators(df, lookback, vol_mult, atr_period, exit_ma_period, trail_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rolling_max_close = close.rolling(window=lookback, min_periods=lookback).max()

    vol_ma = volume.rolling(window=48, min_periods=48).mean()
    volume_ratio = volume / vol_ma

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    bar_range = high - low
    exit_sma = close.rolling(window=exit_ma_period, min_periods=exit_ma_period).mean()

    out = pd.DataFrame(
        {
            "rolling_max_close": rolling_max_close,
            "volume_ma": vol_ma,
            "volume_ratio": volume_ratio,
            "atr": atr,
            "bar_range": bar_range,
            "exit_sma": exit_sma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback, vol_mult, atr_period, exit_ma_period, trail_mult):
    ind = indicators(df, lookback, vol_mult, atr_period, exit_ma_period, trail_mult)

    range_filter_mult = 3.0
    max_hold_bars = 36

    entry_cond = (
        (df["close"] == ind["rolling_max_close"])
        & (ind["volume_ratio"] > vol_mult)
        & (ind["bar_range"] <= range_filter_mult * ind["atr"])
    ).fillna(False)

    n = len(df)
    close_vals = df["close"].values
    exit_sma_vals = ind["exit_sma"].values
    atr_vals = ind["atr"].values
    entry_vals = entry_cond.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    running_max_close = -np.inf

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_vals[i] > running_max_close:
                running_max_close = close_vals[i]

            exit_signal = False

            if not np.isnan(exit_sma_vals[i]) and close_vals[i] < exit_sma_vals[i]:
                exit_signal = True

            if not np.isnan(atr_vals[i]):
                trailing_stop_level = running_max_close - trail_mult * atr_vals[i]
                if close_vals[i] < trailing_stop_level:
                    exit_signal = True

            if bars_held >= max_hold_bars:
                exit_signal = True

            if exit_signal:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                running_max_close = -np.inf
        else:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
                running_max_close = close_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits