import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (60, 200, "int"),
    "pct_low": (5.0, 20.0, "float"),
    "n_down": (2, 6, "int"),
    "exit_level": (0.4, 0.65, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, lookback, pct_low, n_down, exit_level, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    roll_min = low.rolling(lookback, min_periods=lookback).min()
    roll_max = high.rolling(lookback, min_periods=lookback).max()
    range_span = roll_max - roll_min

    range_pos = (close - roll_min) / range_span.replace(0, np.nan)

    down_close = (close < close.shift(1)).astype(int)
    down_streak = down_close.rolling(n_down, min_periods=n_down).sum()

    out = pd.DataFrame(index=df.index)
    out["roll_min"] = roll_min
    out["roll_max"] = roll_max
    out["range_pos"] = range_pos
    out["down_streak"] = down_streak
    return out


def generate_signals(df, lookback, pct_low, n_down, exit_level, hold_max):
    ind = indicators(df, lookback, pct_low, n_down, exit_level, hold_max)

    range_pos = ind["range_pos"]
    down_streak = ind["down_streak"]

    # Señales calculadas sobre la barra ya cerrada, evaluadas en la barra actual
    # (shift(1) para que la decisión de la barra actual use solo información
    # disponible al cierre de la barra anterior).
    range_pos_closed = range_pos.shift(1)
    down_streak_closed = down_streak.shift(1)

    raw_entry = (range_pos_closed < (pct_low / 100.0)) & (down_streak_closed >= n_down)
    raw_entry = raw_entry.fillna(False)

    raw_exit_level = range_pos_closed > exit_level
    raw_exit_level = raw_exit_level.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if raw_exit_level.iloc[i] or bars_in_pos >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0

    return entries, exits