import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_break": (20, 90, "int"),
    "n_trend": (100, 300, "int"),
    "n_exit": (5, 40, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n_break, n_trend, n_exit, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    breakout_level = high.shift(1).rolling(window=n_break, min_periods=n_break).max()
    trend_ma = close.rolling(window=n_trend, min_periods=n_trend).mean()
    exit_level = low.shift(1).rolling(window=n_exit, min_periods=n_exit).min()

    out = pd.DataFrame(index=df.index)
    out["breakout_level"] = breakout_level
    out["trend_ma"] = trend_ma
    out["exit_level"] = exit_level
    return out


def generate_signals(df, n_break, n_trend, n_exit, hold_max):
    ind = indicators(df, n_break, n_trend, n_exit, hold_max)
    close = df["close"]

    raw_entry = (close > ind["breakout_level"]) & (close > ind["trend_ma"])
    raw_exit_break = close < ind["exit_level"]

    raw_entry = raw_entry.fillna(False).to_numpy(copy=True)
    raw_exit_break = raw_exit_break.fillna(False).to_numpy(copy=True)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if raw_exit_break[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index, name="entries")
    exits = pd.Series(exits, index=df.index, name="exits")
    return entries, exits