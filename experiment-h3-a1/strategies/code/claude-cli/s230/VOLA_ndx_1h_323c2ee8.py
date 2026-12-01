import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "k_range": (1.0, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, atr_period, k_range, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(window=atr_period, min_periods=atr_period).mean()

    bar_range = high - low
    range_ratio = bar_range / atr
    midpoint = low + 0.5 * bar_range
    close_vs_mid = close - midpoint
    bearish_strength = open_ - close

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "atr": atr,
            "bar_range": bar_range,
            "range_ratio": range_ratio,
            "midpoint": midpoint,
            "close_vs_mid": close_vs_mid,
            "bearish_strength": bearish_strength,
        },
        index=df.index,
    )

    return out


def generate_signals(df, atr_period, k_range, hold_bars):
    ind = indicators(df, atr_period, k_range, hold_bars)

    bar_range = ind["bar_range"]
    atr = ind["atr"]
    midpoint = ind["midpoint"]

    raw_entry = (
        (df["close"] < df["open"])
        & (bar_range > k_range * atr)
        & (df["close"] > midpoint)
    )
    raw_entry = raw_entry.fillna(False)

    close_arr = df["close"].to_numpy()
    high_arr = df["high"].to_numpy()
    raw_arr = raw_entry.to_numpy()
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    signal_high = np.nan

    for i in range(n):
        if not in_position:
            if raw_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
                signal_high = high_arr[i]
        else:
            bars_held += 1
            if close_arr[i] > signal_high or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits