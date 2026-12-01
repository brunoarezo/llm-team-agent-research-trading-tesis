import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_larga": (100, 300, "int"),
    "pull_n": (5, 30, "int"),
    "k_pull": (1.0, 3.0, "float"),
    "atr_period": (7, 28, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, sma_larga, pull_n, k_pull, atr_period, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(sma_larga).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    rolling_max_pull = high.rolling(pull_n).max()
    pullback_depth = rolling_max_pull - close

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr"] = atr
    out["rolling_max_pull"] = rolling_max_pull
    out["pullback_depth"] = pullback_depth
    out["lower_bound"] = 0.5 * atr
    out["upper_bound"] = k_pull * atr
    return out


def generate_signals(df, sma_larga, pull_n, k_pull, atr_period, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, sma_larga, pull_n, k_pull, atr_period, hold_max)
    sma_trend = ind["sma_trend"]
    pullback_depth = ind["pullback_depth"]
    lower_bound = ind["lower_bound"]
    upper_bound = ind["upper_bound"]
    rolling_max_pull = ind["rolling_max_pull"]

    trend_ok = close > sma_trend
    shallow_pullback = (pullback_depth >= lower_bound) & (pullback_depth <= upper_bound)
    resumption_bar = close > open_

    entries = trend_ok & shallow_pullback & resumption_bar
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_target = np.nan

    close_vals = close.values
    sma_vals = sma_trend.values
    rmax_vals = rolling_max_pull.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            cond_resumed = (not np.isnan(close_vals[i])) and (not np.isnan(entry_target)) and (close_vals[i] > entry_target)
            cond_trend_broken = (not np.isnan(sma_vals[i])) and (close_vals[i] < sma_vals[i])
            cond_time = bars_held >= hold_max

            if cond_resumed or cond_trend_broken or cond_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_target = np.nan
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            entry_idx = i
            entry_target = rmax_vals[i]

    return entries, exits