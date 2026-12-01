import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "range_mult": (1.2, 3.0, "float"),
    "close_quantile": (0.15, 0.45, "float"),
    "trend_period": (100, 300, "int"),
    "max_hold": (3, 30, "int"),
}


def indicators(df, atr_period, range_mult, close_quantile, trend_period, max_hold):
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
    atr = tr.rolling(window=int(atr_period), min_periods=int(atr_period)).mean()

    bar_range = high - low
    range_ratio = bar_range / atr

    denom = bar_range.replace(0, np.nan)
    close_pos = (close - low) / denom

    trend_ma = close.rolling(window=int(trend_period), min_periods=int(trend_period)).mean()

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_range": bar_range,
            "range_ratio": range_ratio,
            "close_pos": close_pos,
            "trend_ma": trend_ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, range_mult, close_quantile, trend_period, max_hold):
    ind = indicators(df, atr_period, range_mult, close_quantile, trend_period, max_hold)

    close = df["close"]
    high = df["high"]

    extreme_bar = (
        (ind["range_ratio"] > range_mult)
        & (ind["close_pos"] < close_quantile)
        & (close > ind["trend_ma"])
    )

    entries = extreme_bar.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    signal_high = high.where(entries)
    active_target = None
    active_bars_left = 0

    entries_arr = entries.to_numpy()
    high_arr = high.to_numpy()
    close_arr = close.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    target_high = np.nan
    bars_left = 0

    for i in range(n):
        if in_position:
            bars_left -= 1
            if close_arr[i] > target_high:
                exits_arr[i] = True
                in_position = False
            elif bars_left <= 0:
                exits_arr[i] = True
                in_position = False

        if not in_position and entries_arr[i]:
            in_position = True
            target_high = high_arr[i]
            bars_left = int(max_hold)

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits