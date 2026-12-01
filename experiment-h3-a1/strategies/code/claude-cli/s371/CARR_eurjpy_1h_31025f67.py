import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (10, 60, "int"),
    "pullback_len": (3, 15, "int"),
    "atr_len": (7, 30, "int"),
    "vol_mult": (0.6, 1.3, "float"),
}


def indicators(df, trend_len, pullback_len, atr_len, vol_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    trend_ma = close.rolling(trend_len).mean()
    trend_ma_prev = trend_ma.shift(trend_len)

    close_pullback_ago = close.shift(pullback_len)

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
    atr_median = atr.rolling(500, min_periods=atr_len).median()
    vol_threshold = atr_median * vol_mult

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["trend_ma_prev"] = trend_ma_prev
    out["close_pullback_ago"] = close_pullback_ago
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["vol_threshold"] = vol_threshold
    return out


def generate_signals(df, trend_len, pullback_len, atr_len, vol_mult):
    close = df["close"]
    ind = indicators(df, trend_len, pullback_len, atr_len, vol_mult)

    trend_ma = ind["trend_ma"]
    trend_ma_prev = ind["trend_ma_prev"]
    close_pullback_ago = ind["close_pullback_ago"]
    atr = ind["atr"]
    vol_threshold = ind["vol_threshold"]

    uptrend = (trend_ma > trend_ma_prev) & (close > trend_ma)
    shallow_pullback = (close < close_pullback_ago) & (close > trend_ma)
    contained_vol = atr < vol_threshold

    entries = uptrend & shallow_pullback & contained_vol
    entries = entries.fillna(False)

    pullback_resolved = close > close_pullback_ago
    carry_broken = close < trend_ma
    exits = (pullback_resolved | carry_broken).fillna(False)

    return entries, exits