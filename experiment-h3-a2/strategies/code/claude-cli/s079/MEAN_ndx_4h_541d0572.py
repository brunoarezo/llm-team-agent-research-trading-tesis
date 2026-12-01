import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sma_long": (120, 260, "int"),
    "sma_short": (20, 60, "int"),
    "slope_n": (10, 40, "int"),
    "k": (1.0, 3.5, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, sma_long, sma_short, slope_n, k, hold_max):
    close = df["close"]

    sma_long_series = close.rolling(sma_long).mean()
    sma_short_series = close.rolling(sma_short).mean()
    std_short = close.rolling(sma_short).std()

    lower_band = sma_short_series - k * std_short

    sma_long_prev = sma_long_series.shift(slope_n)
    slope_up = sma_long_series > sma_long_prev

    out = pd.DataFrame(index=df.index)
    out["sma_long"] = sma_long_series
    out["sma_short"] = sma_short_series
    out["std_short"] = std_short
    out["lower_band"] = lower_band
    out["sma_long_prev"] = sma_long_prev
    out["slope_up"] = slope_up.astype(float)
    out["close"] = close

    return out


def generate_signals(df, sma_long, sma_short, slope_n, k, hold_max):
    ind = indicators(df, sma_long, sma_short, slope_n, k, hold_max)

    close = df["close"]
    valid = ind["sma_long"].notna() & ind["sma_short"].notna() & ind["std_short"].notna() & ind["sma_long_prev"].notna()

    long_condition = (
        valid
        & (ind["slope_up"] > 0.5)
        & (close < ind["lower_band"])
    )

    entries = long_condition.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sma_short_arr = ind["sma_short"].to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            back_above = (not np.isnan(sma_short_arr[i])) and (close_arr[i] > sma_short_arr[i])
            timed_out = bars_in_trade >= hold_max
            if back_above or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits