import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 60, "int"),
    "exit_n": (5, 25, "int"),
    "sma_slow": (30, 120, "int"),
    "slope_lag": (3, 20, "int"),
}


def indicators(df, donchian_n, exit_n, sma_slow, slope_lag):
    close = df["close"]

    donchian_high = close.shift(1).rolling(window=donchian_n, min_periods=donchian_n).max()
    donchian_low_exit = close.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    sma = close.rolling(window=sma_slow, min_periods=sma_slow).mean()
    sma_prev = sma.shift(slope_lag)
    slope = sma - sma_prev

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_slow"] = sma
    out["sma_slow_lagged"] = sma_prev
    out["slope"] = slope

    return out


def generate_signals(df, donchian_n, exit_n, sma_slow, slope_lag):
    ind = indicators(df, donchian_n, exit_n, sma_slow, slope_lag)
    close = df["close"]

    breakout_up = close > ind["donchian_high"]
    slope_positive = ind["slope"] > 0
    slope_negative = ind["slope"] < 0
    breakdown = close < ind["donchian_low_exit"]

    valid = ind["donchian_high"].notna() & ind["slope"].notna()

    entries = (breakout_up & slope_positive & valid).fillna(False)
    exits = (breakdown | slope_negative).fillna(False) & ind["donchian_low_exit"].notna()

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits