import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (5, 30, "int"),
    "ma_slow": (30, 120, "int"),
    "atr_n": (5, 30, "int"),
    "pullback_atr": (0.2, 2.0, "float"),
}


def indicators(df, ma_fast, ma_slow, atr_n, pullback_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_fast = close.rolling(ma_fast).mean()
    sma_slow = close.rolling(ma_slow).mean()

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    rolling_high_fast = high.rolling(ma_fast).max()
    pullback_depth = rolling_high_fast - close
    pullback_threshold = pullback_atr * atr

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["atr"] = atr
    out["rolling_high_fast"] = rolling_high_fast
    out["pullback_depth"] = pullback_depth
    out["pullback_threshold"] = pullback_threshold
    return out


def generate_signals(df, ma_fast, ma_slow, atr_n, pullback_atr):
    ind = indicators(df, ma_fast, ma_slow, atr_n, pullback_atr)
    close = df["close"]

    uptrend = close > ind["sma_slow"]
    shallow_dip = close < ind["sma_fast"]
    not_broken = ind["pullback_depth"] < ind["pullback_threshold"]

    entries = uptrend & shallow_dip & not_broken
    entries = entries.fillna(False)

    resolved = close > ind["sma_fast"]
    structure_broken = close < ind["sma_slow"]
    exits = (resolved | structure_broken).fillna(False)

    return entries, exits