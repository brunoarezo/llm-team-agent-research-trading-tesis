import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (50, 150, "int"),
    "atr_n": (7, 30, "int"),
    "vol_win": (100, 400, "int"),
    "vol_pct": (0.3, 0.7, "float"),
    "persist_n": (2, 6, "int"),
}


def indicators(df, ma_n, atr_n, vol_win, vol_pct, persist_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    norm_vol = atr / close

    vol_threshold = norm_vol.rolling(vol_win, min_periods=vol_win).quantile(vol_pct)

    above_ma = close > sma
    persist_count = above_ma.astype(int).groupby(
        (~above_ma).cumsum()
    ).cumsum()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["norm_vol"] = norm_vol
    out["vol_threshold"] = vol_threshold
    out["above_ma"] = above_ma
    out["persist_count"] = persist_count
    return out


def generate_signals(df, ma_n, atr_n, vol_win, vol_pct, persist_n):
    ind = indicators(df, ma_n, atr_n, vol_win, vol_pct, persist_n)

    valid = ind["sma"].notna() & ind["norm_vol"].notna() & ind["vol_threshold"].notna()

    vol_contained = ind["norm_vol"] < ind["vol_threshold"]
    persisted = ind["persist_count"] >= persist_n

    entries = valid & ind["above_ma"] & vol_contained & persisted

    exits = valid & (~ind["above_ma"] | (ind["norm_vol"] > ind["vol_threshold"]))

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits