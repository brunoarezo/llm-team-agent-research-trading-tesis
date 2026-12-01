import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_break": (20, 60, "int"),
    "n_trend": (100, 300, "int"),
    "n_exit": (5, 30, "int"),
    "hold_max": (30, 120, "int"),
}


def indicators(df, n_break, n_trend, n_exit, hold_max):
    close = df["close"]

    prior_high = close.shift(1).rolling(window=n_break, min_periods=n_break).max()
    prior_low = close.shift(1).rolling(window=n_exit, min_periods=n_exit).min()
    sma_trend = close.rolling(window=n_trend, min_periods=n_trend).mean()

    out = pd.DataFrame(index=df.index)
    out["prior_high_n_break"] = prior_high
    out["prior_low_n_exit"] = prior_low
    out["sma_trend"] = sma_trend
    out["close"] = close
    out["dist_to_break"] = close - prior_high
    out["dist_to_trend"] = close - sma_trend

    return out


def generate_signals(df, n_break, n_trend, n_exit, hold_max):
    close = df["close"]

    prior_high = close.shift(1).rolling(window=n_break, min_periods=n_break).max()
    prior_low = close.shift(1).rolling(window=n_exit, min_periods=n_exit).min()
    sma_trend = close.rolling(window=n_trend, min_periods=n_trend).mean()

    breakout = close > prior_high
    trend_ok = close > sma_trend

    entries = (breakout & trend_ok).fillna(False)

    exit_channel = (close < prior_low).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entries_arr = entries.to_numpy()
    exit_channel_arr = exit_channel.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if exit_channel_arr[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits