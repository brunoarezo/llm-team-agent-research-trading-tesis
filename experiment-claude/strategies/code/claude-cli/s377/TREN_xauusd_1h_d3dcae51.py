import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_trend": (50, 300, "int"),
    "n_fast": (5, 30, "int"),
    "k_lookback": (3, 20, "int"),
    "umbral_profundidad": (0.3, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_trend, n_fast, k_lookback, umbral_profundidad, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(n_trend).mean()
    sma_fast = close.rolling(n_fast).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()

    lowest_k = low.rolling(k_lookback).min()
    pullback_depth = (close - lowest_k) / atr14

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_fast"] = sma_fast
    out["atr14"] = atr14
    out["lowest_k"] = lowest_k
    out["pullback_depth"] = pullback_depth
    return out


def generate_signals(df, n_trend, n_fast, k_lookback, umbral_profundidad, hold_max):
    close = df["close"]
    ind = indicators(df, n_trend, n_fast, k_lookback, umbral_profundidad, hold_max)

    sma_trend = ind["sma_trend"]
    sma_fast = ind["sma_fast"]
    pullback_depth = ind["pullback_depth"]

    trend_up = close > sma_trend
    retraced = close < sma_fast
    depth_material = pullback_depth < umbral_profundidad

    entries_raw = (trend_up & retraced & depth_material).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    sma_fast_vals = sma_fast.values
    close_vals = close.values
    entries_raw_vals = entries_raw.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            resolved = (not np.isnan(sma_fast_vals[i])) and (close_vals[i] > sma_fast_vals[i])
            if resolved or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits