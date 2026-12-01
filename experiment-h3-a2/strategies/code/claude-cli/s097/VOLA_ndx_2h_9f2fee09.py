import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "q_umbral": (0.3, 0.9, "float"),
    "trend_n": (20, 100, "int"),
    "hold_bars": (5, 40, "int"),
}


def indicators(df, atr_n, q_umbral, trend_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    median_lookback = 250
    median_atr = atr.rolling(
        window=median_lookback, min_periods=max(atr_n, 30)
    ).median()

    sma_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()

    contraction_ratio = atr / median_atr
    threshold_level = q_umbral * median_atr

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["median_atr"] = median_atr
    out["contraction_ratio"] = contraction_ratio
    out["threshold_level"] = threshold_level
    out["sma_trend"] = sma_trend
    out["above_trend"] = close > sma_trend

    return out


def generate_signals(df, atr_n, q_umbral, trend_n, hold_bars):
    ind = indicators(df, atr_n, q_umbral, trend_n, hold_bars)

    close = df["close"]
    atr = ind["atr"]
    median_atr = ind["median_atr"]
    sma_trend = ind["sma_trend"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        c = close.iloc[i]
        a = atr.iloc[i]
        m = median_atr.iloc[i]
        s = sma_trend.iloc[i]

        if in_position:
            bars_in_pos += 1
            trend_break = pd.notna(s) and c < s
            if bars_in_pos >= hold_bars or trend_break:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if pd.notna(a) and pd.notna(m) and pd.notna(s):
                if a < (q_umbral * m) and c > s:
                    entries.iloc[i] = True
                    in_position = True
                    bars_in_pos = 0

    return entries, exits