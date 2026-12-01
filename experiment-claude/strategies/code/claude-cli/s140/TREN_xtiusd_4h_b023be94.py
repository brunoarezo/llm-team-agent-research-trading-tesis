import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_n": (5, 40, "int"),
    "slow_n": (40, 150, "int"),
    "exit_bars": (1, 10, "int"),
}


def indicators(df, fast_n, slow_n, exit_bars):
    sma_fast = df["close"].rolling(window=fast_n, min_periods=fast_n).mean()
    sma_slow = df["close"].rolling(window=slow_n, min_periods=slow_n).mean()

    below_fast = (df["close"] < sma_fast).astype(int)
    consec_below = below_fast.groupby((below_fast != below_fast.shift()).cumsum()).cumsum()
    consec_below = consec_below.where(below_fast == 1, 0)

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["diff"] = sma_fast - sma_slow
    out["consec_below_fast"] = consec_below
    return out


def generate_signals(df, fast_n, slow_n, exit_bars):
    ind = indicators(df, fast_n, slow_n, exit_bars)

    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]

    above = sma_fast > sma_slow
    above_prev = above.shift(1)

    cross_up = above & (~above_prev.fillna(False))
    cross_down = (~above) & (above_prev.fillna(False))

    valid = sma_fast.notna() & sma_slow.notna()

    entries = (cross_up & valid).fillna(False)

    exit_by_streak = ind["consec_below_fast"] >= exit_bars
    exit_by_cross = cross_down & valid

    exits = (exit_by_streak | exit_by_cross).fillna(False)

    return entries, exits