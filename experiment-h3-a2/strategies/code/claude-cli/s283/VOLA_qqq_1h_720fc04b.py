import pandas as pd
import numpy as np

PARAM_SPACE = {
    "bb_n": (10, 40, "int"),
    "bb_k": (1.2, 3.2, "float"),
    "trend_n": (30, 150, "int"),
    "hold_max": (3, 15, "int"),
}


def indicators(df, bb_n, bb_k, trend_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    bb_mid = close.rolling(bb_n).mean()
    bb_std = close.rolling(bb_n).std()
    bb_lower = bb_mid - bb_k * bb_std

    trend_ma = close.rolling(trend_n).mean()

    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    tr_median = true_range.rolling(bb_n).median()

    out = pd.DataFrame(index=df.index)
    out["bb_mid"] = bb_mid
    out["bb_lower"] = bb_lower
    out["trend_ma"] = trend_ma
    out["true_range"] = true_range
    out["tr_median"] = tr_median
    return out


def generate_signals(df, bb_n, bb_k, trend_n, hold_max):
    ind = indicators(df, bb_n, bb_k, trend_n, hold_max)
    close = df["close"]

    capitulation = close < ind["bb_lower"]
    uptrend_intact = close > ind["trend_ma"]
    range_expansion = ind["true_range"] > ind["tr_median"]

    entries = capitulation & uptrend_intact & range_expansion
    entries = entries.fillna(False)

    premium_collected = close > ind["bb_mid"]
    premium_collected = premium_collected.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_in_position = 0

    entries_arr = entries.to_numpy()
    exit_signal_arr = premium_collected.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if exit_signal_arr[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits