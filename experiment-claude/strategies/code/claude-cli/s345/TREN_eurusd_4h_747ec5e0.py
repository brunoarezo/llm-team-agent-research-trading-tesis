import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_period": (15, 60, "int"),
    "exit_period": (5, 40, "int"),
    "ma_period": (10, 80, "int"),
    "slope_lookback_frac": (0.3, 0.7, "float"),
}


def indicators(df, entry_period, exit_period, ma_period, slope_lookback_frac):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    entry_period = int(entry_period)
    exit_period = int(exit_period)
    ma_period = int(ma_period)

    # Canal de Donchian superior (excluyendo la barra actual)
    donchian_upper = high.shift(1).rolling(window=entry_period, min_periods=entry_period).max()

    # Canal de Donchian inferior para la salida (excluyendo la barra actual)
    donchian_lower = low.shift(1).rolling(window=exit_period, min_periods=exit_period).min()

    # Media móvil larga sobre el cierre
    ma = close.rolling(window=ma_period, min_periods=ma_period).mean()

    # Pendiente: comparamos la media actual contra su valor hace M/2 barras
    slope_lag = max(1, int(round(ma_period * slope_lookback_frac)))
    ma_lagged = ma.shift(slope_lag)
    ma_slope = ma - ma_lagged

    out = pd.DataFrame(index=df.index)
    out["donchian_upper"] = donchian_upper
    out["donchian_lower"] = donchian_lower
    out["ma"] = ma
    out["ma_lagged"] = ma_lagged
    out["ma_slope"] = ma_slope

    return out


def generate_signals(df, entry_period, exit_period, ma_period, slope_lookback_frac):
    ind = indicators(df, entry_period, exit_period, ma_period, slope_lookback_frac)
    close = df["close"]

    breakout_up = close > ind["donchian_upper"]
    slope_positive = ind["ma_slope"] > 0

    entries = (breakout_up & slope_positive).fillna(False)

    breakdown = close < ind["donchian_lower"]
    exits = breakdown.fillna(False)

    return entries, exits