import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "trend_n": (30, 100, "int"),
    "k": (1.0, 3.0, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, ma_n, trend_n, k, hold_max):
    close = df["close"]

    ma = close.rolling(ma_n).mean()
    sd = close.rolling(ma_n).std()
    trend_ma = close.rolling(trend_n).mean()
    lower_band = ma - k * sd

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["trend_ma"] = trend_ma
    out["close"] = close
    return out


def generate_signals(df, ma_n, trend_n, k, hold_max):
    ind = indicators(df, ma_n, trend_n, k, hold_max)
    close = df["close"]

    below_band = close < ind["lower_band"]
    uptrend = ind["ma"] > ind["trend_ma"]
    falling = close < close.shift(1)

    entries = (below_band & uptrend & falling).fillna(False)

    above_ma = (close > ind["ma"]).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    above_ma_arr = above_ma.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if above_ma_arr[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits