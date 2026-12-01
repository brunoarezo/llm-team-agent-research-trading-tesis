import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_ma": (10, 40, "int"),
    "slow_ma": (40, 120, "int"),
    "atr_n": (7, 28, "int"),
    "pullback_atr": (0.5, 2.5, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, fast_ma, slow_ma, atr_n, pullback_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    fast_mean = close.rolling(fast_ma).mean()
    slow_mean = close.rolling(slow_ma).mean()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    dist_below_fast = fast_mean - close
    pullback_threshold = pullback_atr * atr

    out = pd.DataFrame(index=df.index)
    out["fast_mean"] = fast_mean
    out["slow_mean"] = slow_mean
    out["atr"] = atr
    out["dist_below_fast"] = dist_below_fast
    out["pullback_threshold"] = pullback_threshold
    out["trend_up"] = fast_mean > slow_mean
    out["bullish_bar"] = close > df["open"]
    return out


def generate_signals(df, fast_ma, slow_ma, atr_n, pullback_atr, hold_max):
    ind = indicators(df, fast_ma, slow_ma, atr_n, pullback_atr, hold_max)
    close = df["close"]

    trend_up = ind["trend_up"]
    deep_pullback = ind["dist_below_fast"] >= ind["pullback_threshold"]
    bullish_bar = ind["bullish_bar"]

    valid = ind["fast_mean"].notna() & ind["slow_mean"].notna() & ind["atr"].notna()

    entries = trend_up & deep_pullback & bullish_bar & valid
    entries = entries.fillna(False)

    back_above_fast = close > ind["fast_mean"]

    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    back_above_arr = back_above_fast.fillna(False).to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if back_above_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits