import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_ma": (5, 30, "int"),
    "slow_ma": (40, 120, "int"),
    "pullback_atr": (0.5, 3.0, "float"),
    "stop_frac": (0.01, 0.08, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, fast_ma, slow_ma, pullback_atr, stop_frac, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(fast_ma).mean()
    sma_slow = close.rolling(slow_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    pullback_depth = (sma_slow - low) / atr14

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["atr14"] = atr14
    out["pullback_depth"] = pullback_depth
    out["stop_level"] = sma_slow * (1 - stop_frac)
    return out


def generate_signals(df, fast_ma, slow_ma, pullback_atr, stop_frac, hold_max):
    close = df["close"]
    open_ = df["open"]
    low = df["low"]

    ind = indicators(df, fast_ma, slow_ma, pullback_atr, stop_frac, hold_max)
    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]
    pullback_depth = ind["pullback_depth"]
    stop_level = ind["stop_level"]

    trend_intact = close > sma_slow
    shallow_pullback = close < sma_fast
    not_deep = pullback_depth < pullback_atr
    resumption = close > open_

    entries = (
        trend_intact
        & shallow_pullback
        & not_deep
        & resumption
    ).fillna(False)

    pullback_resolved = close > sma_fast
    structure_broken = close < stop_level

    exits_raw = (pullback_resolved | structure_broken).fillna(False)

    entries = entries.to_numpy()
    exits_raw = exits_raw.to_numpy()
    n = len(close)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if exits_raw[i] or bars_in_pos >= hold_max:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
        if not in_position and entries[i]:
            in_position = True
            bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits