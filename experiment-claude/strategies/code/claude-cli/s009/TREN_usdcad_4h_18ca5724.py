PARAM_SPACE = {
    "fast_period": (10, 40, "int"),
    "slow_period": (50, 150, "int"),
    "stop_loss_pct": (0.5, 4.0, "float"),
}


def indicators(df, fast_period, slow_period, stop_loss_pct):
    sma_fast = df["close"].rolling(window=fast_period, min_periods=fast_period).mean()
    sma_slow = df["close"].rolling(window=slow_period, min_periods=slow_period).mean()

    out = df[["close"]].copy()
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["sma_diff"] = sma_fast - sma_slow
    return out


def generate_signals(df, fast_period, slow_period, stop_loss_pct):
    sma_fast = df["close"].rolling(window=fast_period, min_periods=fast_period).mean()
    sma_slow = df["close"].rolling(window=slow_period, min_periods=slow_period).mean()

    fast_above_slow = sma_fast > sma_slow
    fast_above_slow_prev = fast_above_slow.shift(1)

    cross_up = fast_above_slow & (~fast_above_slow_prev.fillna(False))
    cross_down = (~fast_above_slow) & (fast_above_slow_prev.fillna(False))

    close_above_both = (df["close"] > sma_fast) & (df["close"] > sma_slow)

    entries = cross_up & close_above_both
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index) if False else None

    # Track entry price bar-by-bar to evaluate the stop-loss exit without
    # using any future information.
    close = df["close"].values
    cross_down_vals = cross_down.fillna(False).values
    entries_vals = entries.values

    exits_arr = [False] * n
    in_position = False
    entry_price = None

    for i in range(n):
        if in_position:
            stop_hit = close[i] <= entry_price * (1.0 - stop_loss_pct / 100.0)
            trend_exit = cross_down_vals[i]
            if stop_hit or trend_exit:
                exits_arr[i] = True
                in_position = False
                entry_price = None

        if entries_vals[i] and not in_position:
            in_position = True
            entry_price = close[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits


import pandas as pd
import numpy as np