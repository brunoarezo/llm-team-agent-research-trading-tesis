import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bars": (2, 12, "int"),
    "lookback": (10, 60, "int"),
    "k": (1.0, 4.0, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, n_bars, lookback, k, hold_max):
    close = df["close"]

    ret_n = close.pct_change(n_bars)
    std_n = close.pct_change().rolling(lookback).std()
    sma_lb = close.rolling(lookback).mean()

    lower_band = -k * std_n

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["std_n"] = std_n
    out["lower_band"] = lower_band
    out["sma_lb"] = sma_lb
    out["dist_to_sma"] = close - sma_lb
    return out


def generate_signals(df, n_bars, lookback, k, hold_max):
    close = df["close"]
    ind = indicators(df, n_bars, lookback, k, hold_max)

    ret_n = ind["ret_n"]
    lower_band = ind["lower_band"]
    sma_lb = ind["sma_lb"]

    valid = ret_n.notna() & lower_band.notna() & sma_lb.notna()

    long_condition = valid & (ret_n < lower_band) & (close < sma_lb)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    sma_vals = sma_lb.values
    cond_vals = long_condition.values
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if cond_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            recovered = (not np.isnan(sma_vals[i])) and (close_vals[i] >= sma_vals[i])
            timed_out = bars_in_trade >= hold_max
            if recovered or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits