import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_ma": (10, 40, "int"),
    "slow_ma": (60, 150, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, fast_ma, slow_ma, stop_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(fast_ma).mean()
    sma_slow = close.rolling(slow_ma).mean()

    half = max(int(slow_ma // 2), 1)
    slow_slope = sma_slow - sma_slow.shift(half)

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    stop_level = sma_slow - stop_atr * atr

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["slow_slope"] = slow_slope
    out["atr"] = atr
    out["stop_level"] = stop_level
    return out


def generate_signals(df, fast_ma, slow_ma, stop_atr, hold_max):
    close = df["close"]
    ind = indicators(df, fast_ma, slow_ma, stop_atr, hold_max)

    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]
    slow_slope = ind["slow_slope"]
    stop_level = ind["stop_level"]

    uptrend = (close > sma_slow) & (slow_slope > 0)

    below_fast_now = close < sma_fast
    above_fast_recent = (
        (close.shift(1) > sma_fast.shift(1))
        | (close.shift(2) > sma_fast.shift(2))
        | (close.shift(3) > sma_fast.shift(3))
    )

    pullback_trigger = uptrend & below_fast_now & above_fast_recent

    entries = pullback_trigger.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    close_vals = close.values
    sma_fast_vals = sma_fast.values
    stop_vals = stop_level.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            target_hit = close_vals[i] > sma_fast_vals[i] if not np.isnan(sma_fast_vals[i]) else False
            stop_hit = close_vals[i] < stop_vals[i] if not np.isnan(stop_vals[i]) else False
            time_hit = bars_held >= hold_max

            if target_hit or stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
        else:
            if entries.iloc[i]:
                in_position = True
                entry_idx = i

    return entries, exits