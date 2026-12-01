import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (80, 260, "int"),
    "n_corto": (10, 40, "int"),
    "atr_n": (7, 30, "int"),
    "k_atr": (0.3, 2.5, "float"),
    "trend_break_buffer": (0.0, 2.0, "float"),
}


def indicators(df, n_largo, n_corto, atr_n, k_atr, trend_break_buffer):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_largo = close.rolling(n_largo, min_periods=n_largo).mean()
    sma_corto = close.rolling(n_corto, min_periods=n_corto).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    target_level = sma_corto + k_atr * atr
    trend_break_level = sma_largo * (1.0 - trend_break_buffer / 100.0)

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_corto"] = sma_corto
    out["atr"] = atr
    out["target_level"] = target_level
    out["trend_break_level"] = trend_break_level
    return out


def generate_signals(df, n_largo, n_corto, atr_n, k_atr, trend_break_buffer):
    close = df["close"]
    ind = indicators(df, n_largo, n_corto, atr_n, k_atr, trend_break_buffer)

    sma_largo = ind["sma_largo"]
    sma_corto = ind["sma_corto"]
    target_level = ind["target_level"]
    trend_break_level = ind["trend_break_level"]

    close_prev = close.shift(1)
    sma_corto_prev = sma_corto.shift(1)

    trend_up = close > sma_largo
    was_above_short = close_prev > sma_corto_prev
    pullback_now = close < sma_corto

    valid = sma_largo.notna() & sma_corto.notna() & close_prev.notna() & sma_corto_prev.notna()

    entries = trend_up & was_above_short & pullback_now & valid
    entries = entries.fillna(False)

    target_hit = close > target_level
    trend_broken = close < trend_break_level

    exits = (target_hit | trend_broken) & sma_largo.notna() & target_level.notna()
    exits = exits.fillna(False)

    return entries, exits