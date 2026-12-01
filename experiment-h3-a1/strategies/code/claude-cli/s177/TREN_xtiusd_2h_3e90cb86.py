import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast": (5, 30, "int"),
    "slow": (20, 80, "int"),
    "persist_n": (10, 60, "int"),
    "persist_frac": (0.55, 0.9, "float"),
}


def indicators(df, fast, slow, persist_n, persist_frac):
    close = df["close"]

    sma_fast = close.rolling(window=fast, min_periods=fast).mean()
    sma_slow = close.rolling(window=slow, min_periods=slow).mean()

    above_slow = (close > sma_slow).astype(float)
    persistence = above_slow.rolling(window=persist_n, min_periods=persist_n).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["above_slow"] = above_slow
    out["persistence"] = persistence
    return out


def generate_signals(df, fast, slow, persist_n, persist_frac):
    ind = indicators(df, fast, slow, persist_n, persist_frac)

    trend_up = ind["sma_fast"] > ind["sma_slow"]
    persistent = ind["persistence"] > persist_frac

    condition = (trend_up & persistent).fillna(False)
    condition_prev = condition.shift(1).fillna(False)

    entries = condition & (~condition_prev)

    close_below_fast = df["close"] < ind["sma_fast"]
    persistence_low = ind["persistence"] < 0.5

    exits = (close_below_fast | persistence_low).fillna(False)

    entries = entries.fillna(False)

    return entries, exits