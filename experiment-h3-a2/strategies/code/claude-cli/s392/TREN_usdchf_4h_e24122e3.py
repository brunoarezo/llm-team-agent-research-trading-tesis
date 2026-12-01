import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (5, 30, "int"),
    "ma_slow": (50, 220, "int"),
    "persist_len": (10, 50, "int"),
    "persist_frac": (0.5, 0.85, "float"),
}


def indicators(df, ma_fast, ma_slow, persist_len, persist_frac):
    close = df["close"]

    sma_fast = close.rolling(ma_fast).mean()
    sma_slow = close.rolling(ma_slow).mean()

    above_slow = (close > sma_slow).astype(float)
    persist_fraction = above_slow.rolling(persist_len).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["above_slow"] = above_slow
    out["persist_fraction"] = persist_fraction
    out["close"] = close
    return out


def generate_signals(df, ma_fast, ma_slow, persist_len, persist_frac):
    close = df["close"]

    sma_fast = close.rolling(ma_fast).mean()
    sma_slow = close.rolling(ma_slow).mean()

    above_slow = (close > sma_slow).astype(float)
    persist_fraction = above_slow.rolling(persist_len).mean()

    prev_close = close.shift(1)

    entries = (
        (close > sma_slow)
        & (persist_fraction >= persist_frac)
        & (close > sma_fast)
        & (close > prev_close)
    )

    exits = (close < sma_fast) | (persist_fraction < 0.5)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits