import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (80, 400, "int"),
    "pull_n": (5, 40, "int"),
    "max_hold": (6, 60, "int"),
}


def indicators(df, trend_n, pull_n, max_hold):
    close = df["close"]
    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    sma_pull = close.rolling(pull_n, min_periods=pull_n).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_pull"] = sma_pull
    out["dist_trend"] = close - sma_trend
    out["dist_pull"] = close - sma_pull
    return out


def generate_signals(df, trend_n, pull_n, max_hold):
    close = df["close"]
    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    sma_pull = close.rolling(pull_n, min_periods=pull_n).mean()

    trend_ok = close > sma_trend
    pullback = close < sma_pull

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    trend_ok_arr = trend_ok.to_numpy()
    pullback_arr = pullback.to_numpy()
    close_arr = close.to_numpy()
    sma_trend_arr = sma_trend.to_numpy()
    sma_pull_arr = sma_pull.to_numpy()
    valid_arr = (~np.isnan(sma_trend_arr)) & (~np.isnan(sma_pull_arr))

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not valid_arr[i]:
            continue

        if not in_position:
            if trend_ok_arr[i] and pullback_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            recovered = close_arr[i] > sma_pull_arr[i]
            invalidated = close_arr[i] < sma_trend_arr[i]
            timed_out = bars_held >= max_hold

            if recovered or invalidated or timed_out:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits