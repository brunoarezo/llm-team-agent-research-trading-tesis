import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (80, 250, "int"),
    "ma_short": (10, 40, "int"),
    "atr_len": (7, 28, "int"),
    "pullback_atr": (0.3, 2.5, "float"),
}


def indicators(df, ma_long, ma_short, atr_len, pullback_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_long = close.rolling(ma_long).mean()
    sma_short = close.rolling(ma_short).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    pullback_dist = (sma_short - close) / atr

    out = pd.DataFrame(
        {
            "sma_long": sma_long,
            "sma_short": sma_short,
            "atr": atr,
            "pullback_dist": pullback_dist,
            "low": low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_long, ma_short, atr_len, pullback_atr):
    ind = indicators(df, ma_long, ma_short, atr_len, pullback_atr)
    close = df["close"]
    low = df["low"]

    sma_long = ind["sma_long"]
    sma_short = ind["sma_short"]
    pullback_dist = ind["pullback_dist"]

    structure_up = close > sma_long
    below_short = close < sma_short
    material_pullback = pullback_dist > pullback_atr
    contained = low > sma_long

    entries = structure_up & below_short & material_pullback & contained
    entries = entries.fillna(False)

    recovered_short = close > sma_short
    structure_broken = close < sma_long
    exits = (recovered_short | structure_broken).fillna(False)

    return entries, exits