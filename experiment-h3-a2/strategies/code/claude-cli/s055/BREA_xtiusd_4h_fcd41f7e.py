import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_break": (10, 60, "int"),
    "pos_umbral": (0.5, 0.9, "float"),
    "rango_mult": (0.8, 2.0, "float"),
    "atr_n": (5, 30, "int"),
    "n_trail": (5, 40, "int"),
}


def indicators(df, n_break, pos_umbral, rango_mult, atr_n, n_trail):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)

    max_n_break_prev = high.shift(1).rolling(window=n_break, min_periods=n_break).max()
    min_n_trail_prev = low.shift(1).rolling(window=n_trail, min_periods=n_trail).min()

    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.rolling(window=atr_n, min_periods=atr_n).mean()

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["max_n_break_prev"] = max_n_break_prev
    out["min_n_trail_prev"] = min_n_trail_prev
    out["true_range"] = true_range
    out["atr"] = atr
    out["close_pos"] = close_pos
    out["range_ratio"] = true_range / atr
    return out


def generate_signals(df, n_break, pos_umbral, rango_mult, atr_n, n_trail):
    ind = indicators(df, n_break, pos_umbral, rango_mult, atr_n, n_trail)
    close = df["close"]

    breakout = close > ind["max_n_break_prev"]
    strong_close = ind["close_pos"] > pos_umbral
    convincing_range = ind["range_ratio"] > rango_mult

    entries = (breakout & strong_close & convincing_range).fillna(False)
    exits = (close < ind["min_n_trail_prev"]).fillna(False)

    return entries, exits