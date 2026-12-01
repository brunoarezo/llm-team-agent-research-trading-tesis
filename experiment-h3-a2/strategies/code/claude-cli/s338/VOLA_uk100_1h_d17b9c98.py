import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (7, 30, "int"),
    "mult_atr": (1.2, 3.0, "float"),
    "n_ma": (10, 60, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_atr, mult_atr, n_ma, hold_max):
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

    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    bar_range = high - low
    range_ratio = bar_range / atr

    midpoint = low + 0.5 * bar_range
    close_above_mid = close - midpoint

    ma = close.rolling(n_ma, min_periods=n_ma).mean()
    close_vs_ma = close - ma

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "bar_range": bar_range,
            "range_ratio": range_ratio,
            "midpoint": midpoint,
            "close_above_mid": close_above_mid,
            "ma": ma,
            "close_vs_ma": close_vs_ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, mult_atr, n_ma, hold_max):
    ind = indicators(df, n_atr, mult_atr, n_ma, hold_max)
    close = df["close"]

    expansion = ind["range_ratio"] > mult_atr
    recovered_half = ind["close_above_mid"] > 0
    below_ma = close < ind["ma"]

    entries = expansion & recovered_half & below_ma
    entries = entries.fillna(False)

    valid = ind["atr"].notna() & ind["ma"].notna()
    entries = entries & valid

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    close_above_ma_arr = (close > ind["ma"]).to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if close_above_ma_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits