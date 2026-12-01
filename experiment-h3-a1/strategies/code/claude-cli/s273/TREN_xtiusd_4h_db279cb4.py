import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_slow": (50, 250, "int"),
    "slope_lag": (5, 40, "int"),
    "n_atr": (5, 30, "int"),
    "comp_mult": (0.6, 1.1, "float"),
    "n_break": (10, 60, "int"),
}


def indicators(df, n_slow, slope_lag, n_atr, comp_mult, n_break):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_slow = close.rolling(n_slow).mean()
    sma_slow_lagged = sma_slow.shift(slope_lag)
    slope_positive = sma_slow > sma_slow_lagged

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(n_atr).mean()
    atr_avg = atr.rolling(n_slow).mean()
    compression = atr < comp_mult * atr_avg

    upper_break = high.shift(1).rolling(n_break).max()
    lower_break = low.shift(1).rolling(n_break).min()

    breakout_up = close > upper_break

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_slow_lagged"] = sma_slow_lagged
    out["slope_positive"] = slope_positive.astype(float)
    out["atr"] = atr
    out["atr_avg"] = atr_avg
    out["compression"] = compression.astype(float)
    out["upper_break"] = upper_break
    out["lower_break"] = lower_break
    out["breakout_up"] = breakout_up.astype(float)

    return out


def generate_signals(df, n_slow, slope_lag, n_atr, comp_mult, n_break):
    ind = indicators(df, n_slow, slope_lag, n_atr, comp_mult, n_break)
    close = df["close"]

    entries = (
        (ind["slope_positive"] > 0)
        & (ind["compression"] > 0)
        & (ind["breakout_up"] > 0)
    ).fillna(False)

    exits = (
        (close < ind["lower_break"]) | (close < ind["sma_slow"])
    ).fillna(False)

    return entries, exits