import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow": (40, 150, "int"),
    "fast": (5, 30, "int"),
    "slope_bars": (3, 20, "int"),
    "min_slope_pct": (0.0, 0.5, "float"),
}


def indicators(df, slow, fast, slope_bars, min_slope_pct):
    close = df["close"]

    sma_slow = close.rolling(slow).mean()
    sma_fast = close.rolling(fast).mean()

    sma_slow_prev = sma_slow.shift(slope_bars)
    slope_pct = (sma_slow - sma_slow_prev) / sma_slow_prev * 100.0

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_fast"] = sma_fast
    out["sma_slow_prev"] = sma_slow_prev
    out["slope_pct"] = slope_pct
    return out


def generate_signals(df, slow, fast, slope_bars, min_slope_pct):
    close = df["close"]
    ind = indicators(df, slow, fast, slope_bars, min_slope_pct)

    sma_slow = ind["sma_slow"]
    sma_fast = ind["sma_fast"]
    slope_pct = ind["slope_pct"]

    slope_rising = slope_pct > min_slope_pct

    entries = (close > sma_slow) & slope_rising & (close > sma_fast)

    exits = (close < sma_fast) | (~slope_rising)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits