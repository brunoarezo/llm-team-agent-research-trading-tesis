import pandas as pd
import numpy as np

PARAM_SPACE = {
    "median_len": (15, 90, "int"),
    "slope_len": (3, 15, "int"),
    "mom_len": (10, 70, "int"),
    "atr_mult": (1.5, 4.5, "float"),
    "atr_len": (10, 50, "int"),
}


def indicators(df, median_len, slope_len, mom_len, atr_mult, atr_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    median = close.rolling(median_len).median()
    median_shifted = median.shift(slope_len)
    median_slope = median - median_shifted

    momentum = close - close.shift(mom_len)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    running_max_close = close.cummax()

    out = pd.DataFrame(
        {
            "median": median,
            "median_slope": median_slope,
            "momentum": momentum,
            "atr": atr,
            "running_max_close": running_max_close,
            "trail_stop": running_max_close - atr_mult * atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, median_len, slope_len, mom_len, atr_mult, atr_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    median = close.rolling(median_len).median()
    median_slope = median - median.shift(slope_len)
    momentum = close - close.shift(mom_len)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    entries = (close > median) & (median_slope > 0) & (momentum > 0)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    peak_close = np.nan

    close_vals = close.values
    median_vals = median.values
    atr_vals = atr.values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            if close_vals[i] > peak_close or np.isnan(peak_close):
                peak_close = close_vals[i]

            m = median_vals[i]
            a = atr_vals[i]
            exit_median = (not np.isnan(m)) and close_vals[i] < m
            exit_trail = (not np.isnan(a)) and close_vals[i] < (peak_close - atr_mult * a)

            if exit_median or exit_trail:
                exits_vals[i] = True
                in_position = False
                peak_close = np.nan
        else:
            if entries_vals[i]:
                in_position = True
                peak_close = close_vals[i]

    exits = pd.Series(exits_vals, index=df.index)
    entries = entries & (~exits)

    return entries, exits