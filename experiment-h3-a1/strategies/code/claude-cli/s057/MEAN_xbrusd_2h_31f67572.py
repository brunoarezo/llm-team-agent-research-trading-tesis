import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (80, 300, "int"),
    "ma_short": (10, 40, "int"),
    "k": (0.5, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_long, ma_short, k, hold_max):
    close = df["close"]

    sma_long = close.rolling(ma_long).mean()
    sma_short = close.rolling(ma_short).mean()
    std_short = close.rolling(ma_short).std()
    lower_band = sma_short - k * std_short

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long
    out["sma_short"] = sma_short
    out["std_short"] = std_short
    out["lower_band"] = lower_band
    out["uptrend"] = close > sma_long
    out["dist_to_lower"] = close - lower_band

    return out


def generate_signals(df, ma_long, ma_short, k, hold_max):
    close = df["close"]
    ind = indicators(df, ma_long, ma_short, k, hold_max)

    uptrend = ind["uptrend"]
    below_lower = close < ind["lower_band"]

    entries = (uptrend & below_lower).fillna(False)

    above_short_ma = close > ind["sma_short"]
    exits_signal = above_short_ma.fillna(False)

    entries_idx = np.where(entries.to_numpy())[0]
    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0
    entry_pointer = 0
    entries_arr = entries.to_numpy()
    exits_signal_arr = exits_signal.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if exits_signal_arr[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits