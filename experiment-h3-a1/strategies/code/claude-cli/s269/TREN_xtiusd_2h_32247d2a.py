import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_channel": (15, 60, "int"),
    "n_trend": (40, 150, "int"),
    "n_exit": (3, 20, "int"),
    "max_hold": (10, 80, "int"),
}


def indicators(df, n_channel, n_trend, n_exit, max_hold):
    close = df["close"]

    channel_high = close.rolling(n_channel).max().shift(1)
    trend_ma = close.rolling(n_trend).mean()
    exit_low = close.rolling(n_exit).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["channel_high"] = channel_high
    out["trend_ma"] = trend_ma
    out["exit_low"] = exit_low
    out["above_trend"] = (close > trend_ma).astype(float)
    out["breakout_dist"] = close - channel_high

    return out


def generate_signals(df, n_channel, n_trend, n_exit, max_hold):
    close = df["close"]

    channel_high = close.rolling(n_channel).max().shift(1)
    trend_ma = close.rolling(n_trend).mean()
    exit_low = close.rolling(n_exit).min().shift(1)

    entries = (close > channel_high) & (close > trend_ma)
    exit_signal = close < exit_low

    entries = entries.fillna(False)
    exit_signal = exit_signal.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_arr = exit_signal.to_numpy()
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= max_hold:
                exits_out[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_pos = 0

    exits = pd.Series(exits_out, index=df.index)

    return entries, exits