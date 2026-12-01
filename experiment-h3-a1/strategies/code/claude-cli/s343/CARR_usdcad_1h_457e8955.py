import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_fast": (3, 15, "int"),
    "atr_slow": (20, 60, "int"),
    "compress_ratio": (0.5, 0.95, "float"),
    "trend_window": (20, 100, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_fast, atr_slow, compress_ratio, trend_window):
    tr = _true_range(df)

    atr_fast_ma = tr.rolling(window=atr_fast, min_periods=atr_fast).mean()
    atr_slow_ma = tr.rolling(window=atr_slow, min_periods=atr_slow).mean()

    vol_ratio = atr_fast_ma / atr_slow_ma

    trend_ma = df["close"].rolling(window=trend_window, min_periods=trend_window).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_fast_ma"] = atr_fast_ma
    out["atr_slow_ma"] = atr_slow_ma
    out["vol_ratio"] = vol_ratio
    out["trend_ma"] = trend_ma
    out["compress_ratio_level"] = compress_ratio

    return out


def generate_signals(df, atr_fast, atr_slow, compress_ratio, trend_window):
    ind = indicators(df, atr_fast, atr_slow, compress_ratio, trend_window)

    vol_ratio = ind["vol_ratio"]
    trend_ma = ind["trend_ma"]
    close = df["close"]

    valid = vol_ratio.notna() & trend_ma.notna()

    is_compressed = vol_ratio < compress_ratio
    above_trend = close > trend_ma

    entries = valid & is_compressed & above_trend

    vol_expanded = vol_ratio > 1.0
    below_trend = close < trend_ma

    exits = valid & (vol_expanded | below_trend)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits