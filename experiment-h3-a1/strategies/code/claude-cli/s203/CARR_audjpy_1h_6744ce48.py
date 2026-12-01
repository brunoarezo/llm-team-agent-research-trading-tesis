import numpy as np
import pandas as pd

PARAM_SPACE = {
    "rv_lookback": (8, 48, "int"),
    "comp_pct": (0.15, 0.45, "float"),
    "trend_n": (20, 100, "int"),
    "hold_bars": (6, 60, "int"),
}


def indicators(df, rv_lookback, comp_pct, trend_n, hold_bars):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))
    rv = log_ret.rolling(rv_lookback).std()

    long_window = rv_lookback * 5
    rv_pctile_thr = rv.rolling(long_window).quantile(comp_pct)
    rv_median = rv.rolling(long_window).median()

    sma_trend = close.rolling(trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rv"] = rv
    out["rv_pctile_thr"] = rv_pctile_thr
    out["rv_median"] = rv_median
    out["sma_trend"] = sma_trend
    return out


def generate_signals(df, rv_lookback, comp_pct, trend_n, hold_bars):
    ind = indicators(df, rv_lookback, comp_pct, trend_n, hold_bars)
    close = df["close"]

    rv = ind["rv"]
    rv_thr = ind["rv_pctile_thr"]
    rv_median = ind["rv_median"]
    sma_trend = ind["sma_trend"]

    rv_prev = rv.shift(1)
    rv_thr_prev = rv_thr.shift(1)

    compressed_now = rv < rv_thr
    compressed_prev = rv_prev < rv_thr_prev
    above_trend = close > sma_trend

    entry_cond = (compressed_now & compressed_prev & above_trend).fillna(False)
    break_cond = (rv > rv_median).fillna(False)
    trend_break_cond = (close < sma_trend).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_vals = entry_cond.to_numpy()
    break_vals = break_cond.to_numpy()
    trend_break_vals = trend_break_cond.to_numpy()

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_now = (
                bars_in_trade >= hold_bars
                or break_vals[i]
                or trend_break_vals[i]
            )
            if exit_now:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits