import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (5, 20, "int"),
    "ma_slow": (20, 60, "int"),
    "contraction_q": (0.3, 0.9, "float"),
    "vol_lookback": (2, 8, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_fast, ma_slow, contraction_q, vol_lookback, hold_max):
    close = df["close"]
    volume = df["volume"]

    fast_ma = close.rolling(ma_fast).mean()
    slow_ma = close.rolling(ma_slow).mean()

    uptrend = (fast_ma > slow_ma) & (close > slow_ma)

    recent_vol_avg = volume.rolling(vol_lookback).mean()
    median_vol = volume.rolling(ma_slow).median()
    contraction_ratio = recent_vol_avg / median_vol

    pullback = close < fast_ma
    contracted = contraction_ratio < contraction_q

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["uptrend"] = uptrend
    out["recent_vol_avg"] = recent_vol_avg
    out["median_vol"] = median_vol
    out["contraction_ratio"] = contraction_ratio
    out["pullback"] = pullback
    out["contracted"] = contracted
    return out


def generate_signals(df, ma_fast, ma_slow, contraction_q, vol_lookback, hold_max):
    close = df["close"]
    ind = indicators(df, ma_fast, ma_slow, contraction_q, vol_lookback, hold_max)

    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]
    uptrend = ind["uptrend"]
    contracted = ind["contracted"]
    pullback = ind["pullback"]

    raw_entry = uptrend & pullback & contracted
    raw_entry = raw_entry.fillna(False)

    trend_broken = close < slow_ma
    back_above_fast = close > fast_ma

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    raw_entry_vals = raw_entry.to_numpy()
    trend_broken_vals = trend_broken.fillna(False).to_numpy()
    back_above_fast_vals = back_above_fast.fillna(False).to_numpy()

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if back_above_fast_vals[i] or trend_broken_vals[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits