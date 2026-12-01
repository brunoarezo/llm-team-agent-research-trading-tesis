import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_break": (10, 60, "int"),
    "n_trend": (20, 100, "int"),
    "slope_n": (5, 40, "int"),
    "n_exit": (5, 40, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_break, n_trend, slope_n, n_exit, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Máximo de las n_break barras previas, excluyendo la barra en curso
    highest_break = high.rolling(n_break).max().shift(1)

    # Mínimo de las n_exit barras previas, excluyendo la barra en curso
    lowest_exit = low.rolling(n_exit).min().shift(1)

    # Media larga y su pendiente (valor actual - valor slope_n barras atrás)
    sma_trend = close.rolling(n_trend).mean()
    sma_trend_lag = sma_trend.shift(slope_n)
    slope = sma_trend - sma_trend_lag

    out = pd.DataFrame(index=df.index)
    out["highest_break"] = highest_break
    out["lowest_exit"] = lowest_exit
    out["sma_trend"] = sma_trend
    out["sma_trend_lag"] = sma_trend_lag
    out["slope"] = slope
    return out


def generate_signals(df, n_break, n_trend, slope_n, n_exit, hold_max):
    ind = indicators(df, n_break, n_trend, slope_n, n_exit, hold_max)
    close = df["close"]

    breakout_up = close > ind["highest_break"]
    trend_ok = ind["slope"] > 0
    breakdown = close < ind["lowest_exit"]

    entry_raw = (breakout_up & trend_ok).fillna(False).to_numpy()
    exit_channel = breakdown.fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    bars_since_entry = 0

    for i in range(n):
        if in_pos:
            bars_since_entry += 1
            if exit_channel[i] or bars_since_entry >= hold_max:
                exits[i] = True
                in_pos = False
                continue

        if (not in_pos) and entry_raw[i]:
            entries[i] = True
            in_pos = True
            bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits