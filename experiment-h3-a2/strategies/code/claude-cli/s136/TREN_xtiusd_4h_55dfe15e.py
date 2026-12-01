import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (5, 30, "int"),
    "ma_slow": (20, 100, "int"),
    "slope_n": (3, 20, "int"),
    "exit_confirm": (1, 5, "int"),
}


def indicators(df, ma_fast, ma_slow, slope_n, exit_confirm):
    close = df["close"]

    fast_ma = close.rolling(window=ma_fast, min_periods=ma_fast).mean()
    slow_ma = close.rolling(window=ma_slow, min_periods=ma_slow).mean()

    # Pendiente de la media lenta: diferencia contra su valor 'slope_n' barras atrás.
    slow_ma_lagged = slow_ma.shift(slope_n)
    slow_slope = slow_ma - slow_ma_lagged

    # Cuántas barras consecutivas (incluyendo la actual) lleva el cierre por debajo de la media rápida.
    below_fast = (close < fast_ma).astype(float)
    below_fast_streak = below_fast.rolling(window=exit_confirm, min_periods=exit_confirm).sum()

    out = pd.DataFrame(
        {
            "fast_ma": fast_ma,
            "slow_ma": slow_ma,
            "slow_slope": slow_slope,
            "below_fast_streak": below_fast_streak,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_fast, ma_slow, slope_n, exit_confirm):
    ind = indicators(df, ma_fast, ma_slow, slope_n, exit_confirm)

    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]
    slow_slope = ind["slow_slope"]
    below_fast_streak = ind["below_fast_streak"]

    fast_ma_prev = fast_ma.shift(1)
    slow_ma_prev = slow_ma.shift(1)

    cross_up = (fast_ma_prev <= slow_ma_prev) & (fast_ma > slow_ma)
    cross_down = (fast_ma_prev >= slow_ma_prev) & (fast_ma < slow_ma)

    slope_positive = slow_slope > 0

    entries = cross_up & slope_positive
    entries = entries.fillna(False)

    confirmed_loss = below_fast_streak >= exit_confirm

    exits = confirmed_loss | cross_down
    exits = exits.fillna(False)

    return entries, exits