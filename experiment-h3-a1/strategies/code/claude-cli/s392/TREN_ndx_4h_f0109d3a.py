import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sma_largo": (80, 260, "int"),
    "sma_corto": (8, 35, "int"),
    "prof_max": (0.5, 2.5, "float"),
    "atr_n": (10, 35, "int"),
    "hold_max": (4, 25, "int"),
}


def indicators(df, sma_largo, sma_corto, prof_max, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_l = close.rolling(sma_largo, min_periods=sma_largo).mean()
    sma_c = close.rolling(sma_corto, min_periods=sma_corto).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    lookback_max = high.rolling(sma_corto, min_periods=sma_corto).max()
    retracement_depth = (lookback_max - close) / atr.replace(0, np.nan)

    prev_low = low.shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_l
    out["sma_corto"] = sma_c
    out["atr"] = atr
    out["lookback_max"] = lookback_max
    out["retracement_depth"] = retracement_depth
    out["prev_low"] = prev_low
    return out


def generate_signals(df, sma_largo, sma_corto, prof_max, atr_n, hold_max):
    close = df["close"]
    ind = indicators(df, sma_largo, sma_corto, prof_max, atr_n, hold_max)

    sma_l = ind["sma_largo"]
    sma_c = ind["sma_corto"]
    depth = ind["retracement_depth"]
    prev_low = ind["prev_low"]

    uptrend = close > sma_l
    pullback = close < sma_c
    shallow = depth < prof_max
    bounce = close > prev_low

    entries_raw = uptrend & pullback & shallow & bounce
    entries_raw = entries_raw.fillna(False)

    exit_resolved = close > sma_c
    exit_broken = close < sma_l
    exit_signal_raw = (exit_resolved | exit_broken).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entries_arr = entries_raw.to_numpy()
    exit_arr = exit_signal_raw.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits