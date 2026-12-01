import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (5, 30, "int"),
    "ma_slow": (20, 80, "int"),
    "vol_mult": (1.0, 3.0, "float"),
}


def indicators(df, ma_fast, ma_slow, vol_mult):
    close = df["close"]
    volume = df["volume"]

    sma_fast = close.rolling(ma_fast).mean()
    sma_slow = close.rolling(ma_slow).mean()
    vol_avg = volume.rolling(ma_slow).mean()
    vol_ratio = volume / vol_avg

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["trend_up"] = (sma_fast > sma_slow).astype(float)
    return out


def generate_signals(df, ma_fast, ma_slow, vol_mult):
    ind = indicators(df, ma_fast, ma_slow, vol_mult)

    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]
    vol_ratio = ind["vol_ratio"]

    trend_up = sma_fast > sma_slow
    trend_up_prev = trend_up.shift(1).fillna(False)

    vol_confirm = vol_ratio > vol_mult

    entries = trend_up & vol_confirm
    exits = (~trend_up) & trend_up_prev

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits