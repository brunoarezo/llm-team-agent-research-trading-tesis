import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_period": (40, 150, "int"),
    "atr_period": (7, 25, "int"),
    "atr_avg_period": (25, 80, "int"),
    "atr_expand_mult": (1.2, 2.2, "float"),
    "momentum_lookback": (20, 70, "int"),
}


def indicators(df, sma_period, atr_period, atr_avg_period, atr_expand_mult, momentum_lookback):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_period, min_periods=sma_period).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1.0 / atr_period, min_periods=atr_period, adjust=False).mean()
    atr_avg = atr.rolling(atr_avg_period, min_periods=atr_avg_period).mean()

    momentum = close - close.shift(momentum_lookback)

    atr_ratio = atr / atr_avg

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["atr_avg"] = atr_avg
    out["atr_ratio"] = atr_ratio
    out["momentum"] = momentum
    return out


def generate_signals(df, sma_period, atr_period, atr_avg_period, atr_expand_mult, momentum_lookback):
    ind = indicators(df, sma_period, atr_period, atr_avg_period, atr_expand_mult, momentum_lookback)
    close = df["close"]

    trend_up = close > ind["sma"]
    vol_contained = ind["atr"] < ind["atr_avg"]
    momentum_positive = ind["momentum"] > 0

    entries = trend_up & vol_contained & momentum_positive

    trend_down = close < ind["sma"]
    vol_expanded = ind["atr"] > (ind["atr_avg"] * atr_expand_mult)

    exits = trend_down | vol_expanded

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits