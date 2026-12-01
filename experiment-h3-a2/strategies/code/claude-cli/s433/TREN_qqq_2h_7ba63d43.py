import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "chan_win": (10, 100, "int"),
    "slope_win": (2, 20, "int"),
    "slope_persist": (1, 6, "int"),
    "below_bars": (1, 8, "int"),
}


def indicators(df, chan_win, slope_win, slope_persist, below_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Máximo y mínimo de las `chan_win` barras anteriores, sin incluir la actual.
    roll_max = high.shift(1).rolling(window=chan_win, min_periods=chan_win).max()
    roll_min = low.shift(1).rolling(window=chan_win, min_periods=chan_win).min()

    mid = (roll_max + roll_min) / 2.0

    slope = mid - mid.shift(slope_win)

    slope_positive = slope > 0
    # Pendiente positiva sostenida durante `slope_persist` barras consecutivas.
    slope_persist_ok = (
        slope_positive.rolling(window=slope_persist, min_periods=slope_persist)
        .sum()
        .eq(slope_persist)
    )

    close_above_mid = close > mid

    below_mid = close < mid
    below_streak = (
        below_mid.rolling(window=below_bars, min_periods=below_bars)
        .sum()
        .eq(below_bars)
    )

    out = pd.DataFrame(
        {
            "mid": mid,
            "slope": slope,
            "slope_persist_ok": slope_persist_ok.astype(float),
            "close_above_mid": close_above_mid.astype(float),
            "below_streak": below_streak.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, chan_win, slope_win, slope_persist, below_bars):
    ind = indicators(df, chan_win, slope_win, slope_persist, below_bars)

    slope_persist_ok = ind["slope_persist_ok"] > 0.5
    close_above_mid = ind["close_above_mid"] > 0.5
    slope_le_zero = ind["slope"] <= 0
    below_streak = ind["below_streak"] > 0.5

    valid = ind["mid"].notna() & ind["slope"].notna()

    entries = (slope_persist_ok & close_above_mid & valid).fillna(False)
    exits = ((slope_le_zero | below_streak) & valid).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits