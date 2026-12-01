import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (20, 120, "int"),
    "exit_n": (10, 60, "int"),
    "n_slow": (50, 250, "int"),
    "slope_lag": (5, 40, "int"),
}


def indicators(df, don_n, exit_n, n_slow, slope_lag):
    close = df["close"]

    donchian_high_prev = close.shift(1).rolling(don_n).max()
    donchian_low_prev = close.shift(1).rolling(exit_n).min()

    sma_slow = close.rolling(n_slow).mean()
    sma_slow_lagged = sma_slow.shift(slope_lag)
    sma_slope = sma_slow - sma_slow_lagged

    out = pd.DataFrame(index=df.index)
    out["donchian_high_prev"] = donchian_high_prev
    out["donchian_low_prev"] = donchian_low_prev
    out["sma_slow"] = sma_slow
    out["sma_slow_lagged"] = sma_slow_lagged
    out["sma_slope"] = sma_slope

    return out


def generate_signals(df, don_n, exit_n, n_slow, slope_lag):
    close = df["close"]
    ind = indicators(df, don_n, exit_n, n_slow, slope_lag)

    breakout = close > ind["donchian_high_prev"]
    uptrend = ind["sma_slope"] > 0

    entries = (breakout & uptrend).fillna(False)

    exit_breakdown = close < ind["donchian_low_prev"]
    slope_turns_down = ind["sma_slope"] <= 0

    exits = (exit_breakdown | slope_turns_down).fillna(False)

    return entries, exits