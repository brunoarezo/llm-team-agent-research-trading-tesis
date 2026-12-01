import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (5, 30, "int"),
    "ma_slow": (20, 80, "int"),
    "range_n": (3, 20, "int"),
    "range_ref": (10, 60, "int"),
    "contraction": (0.5, 1.0, "float"),
}


def indicators(df, ma_fast, ma_slow, range_n, range_ref, contraction):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(ma_fast).mean()
    sma_slow = close.rolling(ma_slow).mean()

    bar_range = high - low
    range_short = bar_range.rolling(range_n).mean()
    range_reference = bar_range.rolling(range_ref).mean()
    range_threshold = range_reference * contraction

    cross_up = (sma_fast > sma_slow) & (sma_fast.shift(1) <= sma_slow.shift(1))
    cross_down = (sma_fast < sma_slow) & (sma_fast.shift(1) >= sma_slow.shift(1))

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["bar_range"] = bar_range
    out["range_short"] = range_short
    out["range_reference"] = range_reference
    out["range_threshold"] = range_threshold
    out["cross_up"] = cross_up
    out["cross_down"] = cross_down
    return out


def generate_signals(df, ma_fast, ma_slow, range_n, range_ref, contraction):
    ind = indicators(df, ma_fast, ma_slow, range_n, range_ref, contraction)
    close = df["close"]

    entries = (
        ind["cross_up"]
        & (close > ind["sma_fast"])
        & (close > ind["sma_slow"])
    ).fillna(False)

    range_contraction = ind["range_short"] < ind["range_threshold"]
    exits = (range_contraction | ind["cross_down"]).fillna(False)

    return entries, exits