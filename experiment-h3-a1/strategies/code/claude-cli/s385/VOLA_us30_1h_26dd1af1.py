import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_len": (5, 30, "int"),
    "range_mult": (1.3, 3.5, "float"),
    "trend_len": (20, 100, "int"),
    "max_hold": (3, 30, "int"),
}


def indicators(df, range_len, range_mult, trend_len, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low
    avg_range = bar_range.rolling(range_len, min_periods=range_len).mean().shift(1)

    range_ratio = bar_range / avg_range

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    trend_ma = close.rolling(trend_len, min_periods=trend_len).mean()

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["range_ratio"] = range_ratio
    out["close_pos"] = close_pos
    out["trend_ma"] = trend_ma
    return out


def generate_signals(df, range_len, range_mult, trend_len, max_hold):
    ind = indicators(df, range_len, range_mult, trend_len, max_hold)
    close = df["close"]
    high = df["high"]

    extreme_range = ind["range_ratio"] > range_mult
    lower_half = ind["close_pos"] < 0.5
    uptrend = close > ind["trend_ma"]

    entries = extreme_range & lower_half & uptrend
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    trend_arr = ind["trend_ma"].to_numpy()

    for i in entry_idx:
        target_high = high_arr[i]
        exit_pos = None
        last = min(i + max_hold, n - 1)
        for j in range(i + 1, last + 1):
            broke_structure = (
                not np.isnan(trend_arr[j]) and close_arr[j] < trend_arr[j]
            )
            if close_arr[j] > target_high or broke_structure:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = last
        exits.iloc[exit_pos] = True

    return entries, exits