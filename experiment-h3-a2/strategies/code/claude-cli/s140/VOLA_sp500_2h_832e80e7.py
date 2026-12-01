import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_short": (2, 8, "int"),
    "n_long": (15, 60, "int"),
    "ratio": (0.3, 0.9, "float"),
    "n_trend": (20, 120, "int"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, n_short, n_long, ratio, n_trend, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = (high - low)

    # Solo barras ya cerradas: usamos shift(1) para excluir la barra actual
    range_short = bar_range.rolling(n_short).mean().shift(1)
    range_long = bar_range.rolling(n_long).mean().shift(1)
    sma_trend = close.rolling(n_trend).mean().shift(1)

    contraction_threshold = ratio * range_long
    contraction = range_short < contraction_threshold
    above_trend = close > sma_trend

    out = pd.DataFrame(index=df.index)
    out["range_short"] = range_short
    out["range_long"] = range_long
    out["contraction_threshold"] = contraction_threshold
    out["sma_trend"] = sma_trend
    out["contraction"] = contraction.astype(float)
    out["above_trend"] = above_trend.astype(float)
    return out


def generate_signals(df, n_short, n_long, ratio, n_trend, hold_bars):
    ind = indicators(df, n_short, n_long, ratio, n_trend, hold_bars)

    condition = (ind["contraction"] == 1.0) & (ind["above_trend"] == 1.0)
    condition = condition.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    cond_values = condition.values
    n = len(df)

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if bars_since_entry >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if cond_values[i]:
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0

    return entries, exits