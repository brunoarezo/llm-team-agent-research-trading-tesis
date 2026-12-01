import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (5, 30, "int"),
    "ma_slow": (20, 100, "int"),
    "slope_n": (3, 20, "int"),
    "breakout_n": (5, 60, "int"),
    "exit_n": (5, 60, "int"),
}


def indicators(df, ma_fast, ma_slow, slope_n, breakout_n, exit_n):
    close = df["close"]

    sma_fast = close.rolling(window=ma_fast, min_periods=ma_fast).mean()
    sma_slow = close.rolling(window=ma_slow, min_periods=ma_slow).mean()

    # Pendiente de la media lenta medida sobre slope_n barras (diferencia, no usa datos futuros).
    slope_slow = sma_slow.diff(slope_n)

    # Máximo/mínimo de las barras previas, excluyendo la barra actual.
    breakout_high = close.shift(1).rolling(window=breakout_n, min_periods=breakout_n).max()
    exit_low = close.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["slope_slow"] = slope_slow
    out["breakout_high"] = breakout_high
    out["exit_low"] = exit_low
    return out


def generate_signals(df, ma_fast, ma_slow, slope_n, breakout_n, exit_n):
    close = df["close"]
    ind = indicators(df, ma_fast, ma_slow, slope_n, breakout_n, exit_n)

    trend_up = (close > ind["sma_slow"]) & (ind["sma_fast"] > ind["sma_slow"]) & (ind["slope_slow"] > 0)
    breakout_confirmed = close > ind["breakout_high"]
    raw_entry = trend_up & breakout_confirmed

    exit_ma = close < ind["sma_fast"]
    exit_trail = close < ind["exit_low"]
    raw_exit = exit_ma | exit_trail

    # Todas las condiciones se evalúan con la barra cerrada anterior:
    # la señal usada en la barra t proviene de los datos ya cerrados en t-1.
    entries = raw_entry.shift(1).fillna(False).astype(bool)
    exits = raw_exit.shift(1).fillna(False).astype(bool)

    return entries, exits