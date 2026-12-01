import pandas as pd
import numpy as np

PARAM_SPACE = {
    "squeeze_n": (5, 30, "int"),
    "lookback": (40, 150, "int"),
    "pct_low": (0.05, 0.40, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, squeeze_n, lookback, pct_low, hold_bars):
    close = df["close"]
    ret = close.pct_change()

    rolling_std = ret.rolling(squeeze_n).std()

    rank = rolling_std.rolling(lookback).apply(
        lambda x: (x[:-1] < x[-1]).mean() if len(x) > 1 else np.nan,
        raw=True,
    )

    prior_high = close.shift(1).rolling(squeeze_n).max()
    sma = close.rolling(squeeze_n).mean()
    entry_low = df["low"]

    out = pd.DataFrame(index=df.index)
    out["rolling_std"] = rolling_std
    out["vol_percentile_rank"] = rank
    out["prior_high"] = prior_high
    out["sma_squeeze"] = sma
    out["entry_bar_low"] = entry_low
    return out


def generate_signals(df, squeeze_n, lookback, pct_low, hold_bars):
    close = df["close"]
    ind = indicators(df, squeeze_n, lookback, pct_low, hold_bars)

    is_compressed = ind["vol_percentile_rank"] <= pct_low
    is_breakout = close > ind["prior_high"]

    entries = (is_compressed & is_breakout).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    sma_arr = ind["sma_squeeze"].to_numpy()
    low_at_entry_arr = ind["entry_bar_low"].to_numpy()

    for i in entry_idx:
        stop_level = low_at_entry_arr[i]
        exit_i = None
        for j in range(i + 1, min(i + 1 + hold_bars, n)):
            if close_arr[j] < sma_arr[j]:
                exit_i = j
                break
            if close_arr[j] < stop_level:
                exit_i = j
                break
        if exit_i is None:
            exit_i = min(i + hold_bars, n - 1)
        exits.iloc[exit_i] = True

    return entries, exits