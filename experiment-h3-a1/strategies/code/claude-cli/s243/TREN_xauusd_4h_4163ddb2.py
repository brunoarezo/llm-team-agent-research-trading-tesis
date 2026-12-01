import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_ma": (5, 30, "int"),
    "slow_ma": (30, 100, "int"),
    "lookback": (5, 30, "int"),
    "pullback_atr": (0.5, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, fast_ma, slow_ma, lookback, pullback_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    fast = close.rolling(fast_ma).mean()
    slow = close.rolling(slow_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    rolling_high = high.rolling(lookback).max()
    pullback_dist = rolling_high - close
    pullback_threshold = pullback_atr * atr

    uptrend = (close > slow) & (fast > slow)
    in_pullback_zone = (pullback_dist >= pullback_threshold) & (close > slow)
    bullish_bar = close > df["open"]

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast
    out["slow_ma"] = slow
    out["atr"] = atr
    out["rolling_high"] = rolling_high
    out["pullback_dist"] = pullback_dist
    out["pullback_threshold"] = pullback_threshold
    out["uptrend"] = uptrend.astype(float)
    out["in_pullback_zone"] = in_pullback_zone.astype(float)
    out["bullish_bar"] = bullish_bar.astype(float)

    return out


def generate_signals(df, fast_ma, slow_ma, lookback, pullback_atr, hold_max):
    ind = indicators(df, fast_ma, slow_ma, lookback, pullback_atr, hold_max)
    close = df["close"]

    entries = (
        (ind["uptrend"] > 0)
        & (ind["in_pullback_zone"] > 0)
        & (ind["bullish_bar"] > 0)
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    target_level = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    slow_arr = ind["slow_ma"].to_numpy()
    rolling_high_arr = ind["rolling_high"].to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            broke_target = (
                not np.isnan(target_level) and close_arr[i] > target_level
            )
            trend_broken = (
                not np.isnan(slow_arr[i]) and close_arr[i] < slow_arr[i]
            )
            time_stop = bars_in_trade >= hold_max

            if broke_target or trend_broken or time_stop:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                target_level = np.nan
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_trade = 0
                target_level = rolling_high_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits