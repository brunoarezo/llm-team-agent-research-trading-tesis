import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (40, 220, "int"),
    "pull_len": (4, 25, "int"),
    "exit_len": (4, 25, "int"),
    "hold_bars": (8, 60, "int"),
}


def indicators(df, trend_len, pull_len, exit_len, hold_bars):
    close = df["close"]
    low = df["low"]

    trend_ma = close.rolling(trend_len).mean()

    lag = max(int(trend_len // 4), 1)
    trend_ma_lag = trend_ma.shift(lag)
    trend_slope = trend_ma - trend_ma_lag

    pull_low_min = low.shift(1).rolling(pull_len).min()
    exit_high_max = close.shift(1).rolling(exit_len).max()

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["trend_slope"] = trend_slope
    out["pull_low_min"] = pull_low_min
    out["exit_high_max"] = exit_high_max
    out["dist_to_trend_ma"] = close - trend_ma
    return out


def generate_signals(df, trend_len, pull_len, exit_len, hold_bars):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, trend_len, pull_len, exit_len, hold_bars)
    trend_ma = ind["trend_ma"]
    trend_slope = ind["trend_slope"]
    pull_low_min = ind["pull_low_min"]
    exit_high_max = ind["exit_high_max"]

    uptrend = (close > trend_ma) & (trend_slope > 0)
    pullback_touch = low <= pull_low_min
    above_trend_ma = close > trend_ma

    entries = uptrend & pullback_touch & above_trend_ma
    entries = entries.fillna(False)

    reengage = close > exit_high_max
    trend_broken = close < trend_ma

    exit_signal = (reengage | trend_broken).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_arr = exit_signal.to_numpy()
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_arr[i] or bars_in_trade >= hold_bars:
                exits_out[i] = True
                in_position = False
                bars_in_trade = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_out, index=df.index)

    return entries, exits