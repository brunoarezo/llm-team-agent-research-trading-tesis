import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_channel": (25, 80, "int"),
    "n_exit": (5, 30, "int"),
    "n_slope": (10, 50, "int"),
    "min_hold": (1, 15, "int"),
}


def indicators(df, n_channel, n_exit, n_slope, min_hold):
    close = df["close"]

    upper_channel = close.shift(1).rolling(n_channel).max()
    lower_channel_exit = close.shift(1).rolling(n_exit).min()

    sma_slope = close.rolling(n_slope).mean()
    lookback = max(int(n_slope // 2), 1)
    sma_slope_prev = sma_slope.shift(lookback)
    slope_up = sma_slope > sma_slope_prev

    out = pd.DataFrame(index=df.index)
    out["upper_channel"] = upper_channel
    out["lower_channel_exit"] = lower_channel_exit
    out["sma_slope"] = sma_slope
    out["sma_slope_prev"] = sma_slope_prev
    out["slope_up"] = slope_up.astype(float)

    return out


def generate_signals(df, n_channel, n_exit, n_slope, min_hold):
    close = df["close"]

    ind = indicators(df, n_channel, n_exit, n_slope, min_hold)

    breakout = close > ind["upper_channel"]
    slope_up = ind["slope_up"] > 0.5

    entries = (breakout & slope_up).fillna(False)

    below_exit_channel = close < ind["lower_channel_exit"]
    below_slope_sma = close < ind["sma_slope"]

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_in_position = 0

    entries_arr = entries.to_numpy()
    below_exit_arr = below_exit_channel.fillna(False).to_numpy()
    below_slope_arr = below_slope_sma.fillna(False).to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_position += 1
            exit_channel_hit = below_exit_arr[i]
            exit_slope_hit = below_slope_arr[i] and bars_in_position >= min_hold

            if exit_channel_hit or exit_slope_hit:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits