import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_fast": (6, 48, "int"),
    "vol_slow": (60, 300, "int"),
    "vol_ratio_in": (0.5, 1.2, "float"),
    "vol_ratio_out": (1.0, 2.5, "float"),
    "trend_len": (30, 240, "int"),
}


def indicators(df, vol_fast, vol_slow, vol_ratio_in, vol_ratio_out, trend_len):
    close = df["close"]
    ret = np.log(close / close.shift(1))

    rv_fast = ret.rolling(vol_fast).std()
    rv_slow = ret.rolling(vol_slow).std()

    vol_ratio = rv_fast / rv_slow

    sma_trend = close.rolling(trend_len).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["rv_fast"] = rv_fast
    out["rv_slow"] = rv_slow
    out["vol_ratio"] = vol_ratio
    out["sma_trend"] = sma_trend
    out["close"] = close
    return out


def generate_signals(df, vol_fast, vol_slow, vol_ratio_in, vol_ratio_out, trend_len):
    ind = indicators(df, vol_fast, vol_slow, vol_ratio_in, vol_ratio_out, trend_len)

    vol_ratio = ind["vol_ratio"]
    close = ind["close"]
    sma_trend = ind["sma_trend"]

    uptrend = close > sma_trend
    downtrend = close < sma_trend

    cheap_vol = vol_ratio < vol_ratio_in
    expensive_vol = vol_ratio > vol_ratio_out

    entries = cheap_vol & uptrend
    exits = expensive_vol | downtrend

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits