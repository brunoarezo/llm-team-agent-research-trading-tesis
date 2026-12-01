import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_slow": (60, 250, "int"),
    "slope_lag": (5, 40, "int"),
    "atr_n": (7, 30, "int"),
    "vol_pct": (0.20, 0.60, "float"),
    "vol_exit_pct": (0.80, 0.97, "float"),
}


def indicators(df, n_slow, slope_lag, atr_n, vol_pct, vol_exit_pct):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_slow = close.rolling(n_slow).mean()
    sma_slow_lagged = sma_slow.shift(slope_lag)
    slope = sma_slow - sma_slow_lagged

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()
    atr_ratio = atr / close

    window = 250
    min_p = max(20, window // 5)
    entry_threshold = atr_ratio.rolling(window, min_periods=min_p).quantile(vol_pct)
    exit_threshold = atr_ratio.rolling(window, min_periods=min_p).quantile(vol_exit_pct)

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_slow_lagged"] = sma_slow_lagged
    out["slope"] = slope
    out["atr"] = atr
    out["atr_ratio"] = atr_ratio
    out["entry_threshold"] = entry_threshold
    out["exit_threshold"] = exit_threshold
    return out


def generate_signals(df, n_slow, slope_lag, atr_n, vol_pct, vol_exit_pct):
    close = df["close"]
    ind = indicators(df, n_slow, slope_lag, atr_n, vol_pct, vol_exit_pct)

    trend_up = close > ind["sma_slow"]
    positive_slope = ind["slope"] > 0
    low_vol = ind["atr_ratio"] < ind["entry_threshold"]

    entries = trend_up & positive_slope & low_vol
    entries = entries.fillna(False)

    trend_down = close < ind["sma_slow"]
    vol_expansion = ind["atr_ratio"] > ind["exit_threshold"]

    exits = trend_down | vol_expansion
    exits = exits.fillna(False)

    return entries, exits