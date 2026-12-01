import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "fast_len": (5, 40, "int"),
    "slow_len": (100, 500, "int"),
    "ratio_in": (0.6, 1.1, "float"),
    "ratio_out": (1.0, 1.6, "float"),
    "trend_len": (40, 260, "int"),
}


def indicators(df, fast_len, slow_len, ratio_in, ratio_out, trend_len):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    rv_fast = log_ret.rolling(window=fast_len, min_periods=fast_len).std()
    rv_slow = log_ret.rolling(window=slow_len, min_periods=slow_len).std()

    ratio = rv_fast / rv_slow

    trend_sma = close.rolling(window=trend_len, min_periods=trend_len).mean()

    out = pd.DataFrame(index=df.index)
    out["rv_fast"] = rv_fast
    out["rv_slow"] = rv_slow
    out["ratio"] = ratio
    out["trend_sma"] = trend_sma
    out["close"] = close

    return out


def generate_signals(df, fast_len, slow_len, ratio_in, ratio_out, trend_len):
    ind = indicators(df, fast_len, slow_len, ratio_in, ratio_out, trend_len)

    ratio = ind["ratio"]
    close = ind["close"]
    trend_sma = ind["trend_sma"]

    valid = ratio.notna() & trend_sma.notna()

    above_trend = close > trend_sma
    below_trend = close < trend_sma

    entries = valid & (ratio < ratio_in) & above_trend
    exits = valid & ((ratio > ratio_out) | below_trend)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits