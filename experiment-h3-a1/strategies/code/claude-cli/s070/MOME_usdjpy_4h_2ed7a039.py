import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_trend": (20, 100, "int"),
    "n_mom": (5, 30, "int"),
    "n_fast": (5, 30, "int"),
    "n_range": (30, 80, "int"),
    "max_hold": (5, 40, "int"),
}


def indicators(df, n_trend, n_mom, n_fast, n_range, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(n_trend).mean()
    sma_fast = close.rolling(n_fast).mean()

    mom = close.pct_change(n_mom)

    bar_range = (high - low)
    range_median = bar_range.rolling(n_range).median()

    denom = bar_range.replace(0, np.nan)
    close_pos = (close - low) / denom

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_fast"] = sma_fast
    out["momentum"] = mom
    out["bar_range"] = bar_range
    out["range_median"] = range_median
    out["close_pos"] = close_pos
    return out


def generate_signals(df, n_trend, n_mom, n_fast, n_range, max_hold):
    close = df["close"]
    ind = indicators(df, n_trend, n_mom, n_fast, n_range, max_hold)

    trend_ok = close > ind["sma_trend"]
    mom_ok = ind["momentum"] > 0
    close_pos_ok = ind["close_pos"] > 0.66
    range_ok = ind["bar_range"] > ind["range_median"]

    entries = trend_ok & mom_ok & close_pos_ok & range_ok
    entries = entries.fillna(False)

    exit_ma = close < ind["sma_fast"]
    exit_ma = exit_ma.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    entries_arr = entries.to_numpy()
    exit_ma_arr = exit_ma.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if exit_ma_arr[i] or bars_since_entry >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0

        if not in_position and entries_arr[i]:
            in_position = True
            bars_since_entry = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits