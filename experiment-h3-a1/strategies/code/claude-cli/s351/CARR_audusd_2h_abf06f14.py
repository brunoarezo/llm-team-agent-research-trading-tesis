import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_fast": (3, 15, "int"),
    "atr_slow": (15, 60, "int"),
    "contraction_ratio": (0.5, 0.95, "float"),
    "sma_filter": (20, 120, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, atr_fast, atr_slow, contraction_ratio, sma_filter):
    tr = _true_range(df)

    atr_fast_val = tr.rolling(window=atr_fast, min_periods=atr_fast).mean()
    atr_slow_val = tr.rolling(window=atr_slow, min_periods=atr_slow).mean()

    ratio = atr_fast_val / atr_slow_val
    sma = df["close"].rolling(window=sma_filter, min_periods=sma_filter).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_fast"] = atr_fast_val
    out["atr_slow"] = atr_slow_val
    out["vol_ratio"] = ratio
    out["sma_filter"] = sma
    out["close_above_sma"] = df["close"] - sma

    return out


def generate_signals(df, atr_fast, atr_slow, contraction_ratio, sma_filter):
    ind = indicators(df, atr_fast, atr_slow, contraction_ratio, sma_filter)

    contracted = ind["vol_ratio"] < contraction_ratio
    expanded = ind["vol_ratio"] > 1.0
    above_sma = df["close"] > ind["sma_filter"]
    below_sma = df["close"] < ind["sma_filter"]

    valid = ind["vol_ratio"].notna() & ind["sma_filter"].notna()

    entries = (contracted & above_sma & valid).fillna(False)
    exits = (expanded | below_sma) & valid
    exits = exits.fillna(False)

    return entries, exits