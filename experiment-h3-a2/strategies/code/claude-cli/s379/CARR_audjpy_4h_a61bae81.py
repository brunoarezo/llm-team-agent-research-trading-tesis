import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_ma": (5, 30, "int"),
    "slow_ma": (40, 150, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, fast_ma, slow_ma, hold_max):
    close = df["close"]

    sma_fast = close.rolling(window=fast_ma, min_periods=fast_ma).mean()
    sma_slow = close.rolling(window=slow_ma, min_periods=slow_ma).mean()

    prev_bar_return = close.shift(1) - close.shift(2)

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["prev_bar_return"] = prev_bar_return
    out["trend_intact"] = (close > sma_slow).astype(float)
    out["pullback"] = (close < sma_fast).astype(float)
    return out


def generate_signals(df, fast_ma, slow_ma, hold_max):
    close = df["close"]

    sma_fast = close.rolling(window=fast_ma, min_periods=fast_ma).mean()
    sma_slow = close.rolling(window=slow_ma, min_periods=slow_ma).mean()

    prev_close = close.shift(1)
    prev_prev_close = close.shift(2)
    prev_bar_negative = prev_close < prev_prev_close

    trend_intact = close > sma_slow
    pullback = close < sma_fast

    entries = trend_intact & pullback & prev_bar_negative
    entries = entries.fillna(False)

    pullback_resolved = close > sma_fast
    pullback_resolved = pullback_resolved.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entries_arr = entries.values
    resolved_arr = pullback_resolved.values
    exits_arr = np.zeros(n, dtype=bool)
    entries_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                bars_in_position = 0
                entries_out[i] = True
        else:
            bars_in_position += 1
            if resolved_arr[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits