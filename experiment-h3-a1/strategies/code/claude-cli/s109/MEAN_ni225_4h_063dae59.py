import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (2, 12, "int"),
    "n": (20, 120, "int"),
    "p": (10.0, 40.0, "float"),
    "sma_n": (20, 100, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, k, n, p, sma_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = (high - low) / close
    rr = bar_range.rolling(window=k, min_periods=k).sum()

    rr_percentile = rr.rolling(window=n, min_periods=n).apply(
        lambda x: (x.rank(pct=True).iloc[-1]) * 100.0, raw=False
    )
    rr_median = rr.rolling(window=n, min_periods=n).median()

    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["rr"] = rr
    out["rr_percentile"] = rr_percentile
    out["rr_median"] = rr_median
    out["sma"] = sma
    out["threshold_p"] = p
    return out


def generate_signals(df, k, n, p, sma_n, hold_max):
    ind = indicators(df, k, n, p, sma_n, hold_max)
    close = df["close"]

    rr = ind["rr"]
    rr_percentile = ind["rr_percentile"]
    rr_median = ind["rr_median"]
    sma = ind["sma"]

    valid = rr.notna() & rr_percentile.notna() & rr_median.notna() & sma.notna()

    trend_up = close > sma
    contraction = rr_percentile <= p

    entries = valid & contraction & trend_up
    entries = entries.fillna(False)

    n_bars = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n_bars, dtype=bool)
    rr_arr = rr.to_numpy()
    rr_median_arr = rr_median.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = sma.to_numpy()

    for i in range(n_bars):
        if in_position:
            bars_in_trade += 1
            expansion_exit = (
                not np.isnan(rr_arr[i])
                and not np.isnan(rr_median_arr[i])
                and rr_arr[i] > rr_median_arr[i]
            )
            trend_break = (
                not np.isnan(sma_arr[i]) and close_arr[i] < sma_arr[i]
            )
            time_exit = bars_in_trade >= hold_max

            if expansion_exit or trend_break or time_exit:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits