import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_ma": (20, 120, "int"),
    "fast_ma": (4, 20, "int"),
    "pullback_bars": (2, 8, "int"),
    "hold_max": (8, 40, "int"),
}


def indicators(df, slow_ma, fast_ma, pullback_bars, hold_max):
    close = df["close"]

    sma_slow = close.rolling(slow_ma).mean()
    sma_fast = close.rolling(fast_ma).mean()
    sma_slow_prev = sma_slow.shift(slow_ma)
    slow_slope_up = sma_slow > sma_slow_prev
    structural_trend_up = (close > sma_slow) & slow_slope_up

    pullback_ret = close.pct_change(pullback_bars)
    short_pullback = (close < sma_fast) & (pullback_ret < 0)

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_fast"] = sma_fast
    out["sma_slow_prev"] = sma_slow_prev
    out["slow_slope_up"] = slow_slope_up.astype(float)
    out["structural_trend_up"] = structural_trend_up.astype(float)
    out["pullback_ret"] = pullback_ret
    out["short_pullback"] = short_pullback.astype(float)

    return out


def generate_signals(df, slow_ma, fast_ma, pullback_bars, hold_max):
    close = df["close"]

    sma_slow = close.rolling(slow_ma).mean()
    sma_fast = close.rolling(fast_ma).mean()
    sma_slow_prev = sma_slow.shift(slow_ma)

    structural_trend_up = (close > sma_slow) & (sma_slow > sma_slow_prev)
    pullback_ret = close.pct_change(pullback_bars)
    short_pullback = (close < sma_fast) & (pullback_ret < 0)

    entry_raw = structural_trend_up & short_pullback
    entries = entry_raw.shift(1).fillna(False).astype(bool)

    exit_pullback_closed = close > sma_fast
    exit_structure_broken = close < sma_slow
    exit_raw = exit_pullback_closed | exit_structure_broken
    exits_signal = exit_raw.shift(1).fillna(False).astype(bool)

    n = len(df)
    entries_arr = entries.to_numpy()
    exits_arr = exits_signal.to_numpy()
    final_exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exits_arr[i] or bars_held >= hold_max:
                final_exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_held = 0

    exits = pd.Series(final_exits, index=df.index)

    return entries, exits