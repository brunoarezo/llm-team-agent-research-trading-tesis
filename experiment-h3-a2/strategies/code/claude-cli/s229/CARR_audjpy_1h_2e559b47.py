import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_window": (5, 60, "int"),
    "vol_frac": (0.3, 0.9, "float"),
    "vol_exit": (1.0, 3.0, "float"),
    "trend_n": (10, 100, "int"),
}


def indicators(df, vol_window, vol_frac, vol_exit, trend_n):
    close = df["close"]
    volume = df["volume"]

    tick_ma = volume.rolling(window=vol_window, min_periods=vol_window).mean()
    trend_ma = close.rolling(window=trend_n, min_periods=trend_n).mean()

    vol_ratio = volume / tick_ma

    out = pd.DataFrame(index=df.index)
    out["tick_ma"] = tick_ma
    out["trend_ma"] = trend_ma
    out["vol_ratio"] = vol_ratio
    out["entry_threshold"] = vol_frac * tick_ma
    out["exit_threshold"] = vol_exit * tick_ma
    return out


def generate_signals(df, vol_window, vol_frac, vol_exit, trend_n):
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, vol_window, vol_frac, vol_exit, trend_n)
    tick_ma = ind["tick_ma"]
    trend_ma = ind["trend_ma"]

    calm_regime = volume < (vol_frac * tick_ma)
    carry_paying = close > trend_ma
    entries = (calm_regime & carry_paying).fillna(False)

    activity_expansion = volume > (vol_exit * tick_ma)
    trend_broken = close < trend_ma
    exits = (activity_expansion | trend_broken).fillna(False)

    return entries, exits