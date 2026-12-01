import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_ma": (50, 300, "int"),
    "atr_len": (5, 30, "int"),
    "vol_ma": (20, 120, "int"),
    "vol_mult": (1.05, 2.0, "float"),
}


def indicators(df, trend_ma, atr_len, vol_ma, vol_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_ma).mean()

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
    atr_ma = atr.rolling(vol_ma).mean()
    vol_threshold = atr_ma * vol_mult

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr"] = atr
    out["atr_ma"] = atr_ma
    out["vol_threshold"] = vol_threshold
    out["above_trend"] = close > sma_trend
    out["vol_expanded"] = atr > vol_threshold
    return out


def generate_signals(df, trend_ma, atr_len, vol_ma, vol_mult):
    ind = indicators(df, trend_ma, atr_len, vol_ma, vol_mult)

    above_trend = ind["above_trend"].fillna(False)
    vol_not_expanded = (~ind["vol_expanded"]).fillna(False)

    valid = ind["sma_trend"].notna() & ind["atr"].notna() & ind["atr_ma"].notna()

    entries = above_trend & vol_not_expanded & valid
    exits = (ind["vol_expanded"].fillna(False) | (~above_trend)) & valid

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits