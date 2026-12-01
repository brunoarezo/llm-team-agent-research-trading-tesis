import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_breakout": (10, 60, "int"),
    "m_exit": (5, 30, "int"),
    "ma_period": (50, 200, "int"),
}


def indicators(df, n_breakout, m_exit, ma_period):
    high_roll_max = df["high"].rolling(window=n_breakout, min_periods=n_breakout).max()
    low_roll_min = df["low"].rolling(window=m_exit, min_periods=m_exit).min()
    ma = df["close"].rolling(window=ma_period, min_periods=ma_period).mean()

    out = pd.DataFrame(index=df.index)
    out["high_roll_max"] = high_roll_max
    out["low_roll_min"] = low_roll_min
    out["ma"] = ma
    out["close_vs_ma"] = df["close"] - ma
    return out


def generate_signals(df, n_breakout, m_exit, ma_period):
    ind = indicators(df, n_breakout, m_exit, ma_period)

    prev_high_max = ind["high_roll_max"].shift(1)
    prev_low_min = ind["low_roll_min"].shift(1)
    prev_ma = ind["ma"].shift(1)

    entries = (df["close"] > prev_high_max) & (df["close"] > prev_ma)
    exits = (df["close"] < prev_low_min) | (df["close"] < prev_ma)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits