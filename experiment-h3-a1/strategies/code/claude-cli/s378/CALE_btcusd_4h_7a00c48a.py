import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_win": (10, 60, "int"),
    "dd_max": (0.05, 0.35, "float"),
    "hold_bars": (6, 18, "int"),
}


def indicators(df, ma_win, dd_max, hold_bars):
    close = df["close"]

    ma = close.rolling(window=ma_win, min_periods=ma_win).mean()

    rolling_max = close.rolling(window=ma_win, min_periods=ma_win).max()
    drawdown = (rolling_max - close) / rolling_max

    is_friday = df.index.weekday == 4
    hour = df.index.hour
    is_last_friday_bar = is_friday & (hour >= 20)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["drawdown"] = drawdown
    out["above_ma"] = close > ma
    out["low_stress"] = drawdown < dd_max
    out["is_last_friday_bar"] = is_last_friday_bar
    return out


def generate_signals(df, ma_win, dd_max, hold_bars):
    ind = indicators(df, ma_win, dd_max, hold_bars)

    entries = ind["is_last_friday_bar"] & ind["above_ma"] & ind["low_stress"]
    entries = entries.fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=df.index)
    exit_positions = entry_idx + hold_bars
    valid = exit_positions < n
    exits.iloc[exit_positions[valid]] = True

    return entries, exits