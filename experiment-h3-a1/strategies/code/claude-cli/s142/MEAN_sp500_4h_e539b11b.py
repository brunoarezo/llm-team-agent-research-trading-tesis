import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (30, 120, "int"),
    "pull_n": (5, 25, "int"),
    "vol_win": (10, 50, "int"),
    "vol_k": (0.5, 1.0, "float"),
}


def indicators(df, trend_n, pull_n, vol_win, vol_k):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()
    pull_ma = close.rolling(pull_n, min_periods=pull_n).mean()

    vol_avg = volume.rolling(vol_win, min_periods=vol_win).mean()
    vol_ratio = volume / vol_avg

    midpoint = (high + low) / 2.0
    close_above_mid = close - midpoint

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["pull_ma"] = pull_ma
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["vol_k_threshold"] = vol_k
    out["close_above_mid"] = close_above_mid
    out["uptrend_regime"] = close > trend_ma
    out["pullback"] = close < pull_ma
    out["exhaustion"] = vol_ratio < vol_k
    out["defended_bar"] = close_above_mid > 0

    return out


def generate_signals(df, trend_n, pull_n, vol_win, vol_k):
    ind = indicators(df, trend_n, pull_n, vol_win, vol_k)

    entries = (
        ind["uptrend_regime"]
        & ind["pullback"]
        & ind["exhaustion"]
        & ind["defended_bar"]
    ).fillna(False)

    exits = (
        (df["close"] > ind["pull_ma"]) | (df["close"] < ind["trend_ma"])
    ).fillna(False)

    return entries, exits