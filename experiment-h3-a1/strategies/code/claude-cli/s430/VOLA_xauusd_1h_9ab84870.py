import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_len": (8, 60, "int"),
    "decay_ratio": (0.35, 0.85, "float"),
    "trend_len": (60, 250, "int"),
    "hold_bars": (8, 60, "int"),
}


def indicators(df, vol_len, decay_ratio, trend_len, hold_bars):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    rv = log_ret.rolling(window=vol_len, min_periods=vol_len).std()
    rv_past = rv.shift(vol_len)
    rv_ratio = rv / rv_past

    sma_trend = close.rolling(window=trend_len, min_periods=trend_len).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rv"] = rv
    out["rv_past"] = rv_past
    out["rv_ratio"] = rv_ratio
    out["sma_trend"] = sma_trend
    out["decay_threshold"] = decay_ratio
    return out


def generate_signals(df, vol_len, decay_ratio, trend_len, hold_bars):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    rv = log_ret.rolling(window=vol_len, min_periods=vol_len).std()
    rv_past = rv.shift(vol_len)

    sma_trend = close.rolling(window=trend_len, min_periods=trend_len).mean()

    deflated = rv <= (decay_ratio * rv_past)
    uptrend = close > sma_trend

    raw_entry = deflated & uptrend & rv.notna() & rv_past.notna() & sma_trend.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_rv = np.nan

    rv_vals = rv.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            rv_now = rv_vals[i]
            reexpanded = (not np.isnan(rv_now)) and (not np.isnan(entry_rv)) and (rv_now > entry_rv)
            if bars_held >= hold_bars or reexpanded:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_rv = np.nan
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_rv = rv_vals[i]

    return entries, exits