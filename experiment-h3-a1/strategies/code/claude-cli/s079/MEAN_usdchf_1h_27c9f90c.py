import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (10, 60, "int"),
    "k": (1.0, 3.5, "float"),
    "mom_bars": (2, 12, "int"),
    "range_mult": (1.2, 4.0, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, n, k, mom_bars, range_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(n, min_periods=n).mean()
    std = close.rolling(n, min_periods=n).std(ddof=0)
    lower_band = ma - k * std

    mom_return = close.pct_change(mom_bars)

    bar_range = high - low
    median_range = bar_range.rolling(n, min_periods=n).median()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["std"] = std
    out["lower_band"] = lower_band
    out["mom_return"] = mom_return
    out["bar_range"] = bar_range
    out["median_range"] = median_range
    out["range_ratio"] = bar_range / median_range
    return out


def generate_signals(df, n, k, mom_bars, range_mult, hold_max):
    ind = indicators(df, n, k, mom_bars, range_mult, hold_max)
    close = df["close"]

    entries = (
        (close < ind["lower_band"])
        & (ind["mom_return"] < 0)
        & (ind["range_ratio"] > range_mult)
    )
    entries = entries.fillna(False)

    n_bars = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    ma_vals = ind["ma"].values
    close_vals = close.values
    entries_vals = entries.values

    for i in range(n_bars):
        if in_position:
            bars_in_trade += 1
            ma_i = ma_vals[i]
            exit_by_ma = (not math.isnan(ma_i)) and (close_vals[i] > ma_i)
            exit_by_time = bars_in_trade >= hold_max
            if exit_by_ma or exit_by_time:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_vals[i]:
                in_position = True
                bars_in_trade = 0

    return entries, exits