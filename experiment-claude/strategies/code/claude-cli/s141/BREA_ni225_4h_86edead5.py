import pandas as pd
import numpy as np

PARAM_SPACE = {
    "breakout_n": (10, 50, "int"),
    "trend_n": (30, 150, "int"),
    "exit_n": (5, 30, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, breakout_n, trend_n, exit_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Máximo de las breakout_n barras PREVIAS (excluye la barra actual)
    breakout_level = high.rolling(window=breakout_n, min_periods=breakout_n).max().shift(1)

    # Media móvil simple de tendencia de fondo (usa hasta la barra actual, sin futuro)
    sma_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()

    # Mínimo de las exit_n barras PREVIAS (canal de Donchian inverso para salida)
    exit_level = low.rolling(window=exit_n, min_periods=exit_n).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["breakout_level"] = breakout_level
    out["sma_trend"] = sma_trend
    out["exit_level"] = exit_level
    out["close"] = close
    return out


def generate_signals(df, breakout_n, trend_n, exit_n, hold_max):
    ind = indicators(df, breakout_n, trend_n, exit_n, hold_max)

    close = df["close"]
    breakout_level = ind["breakout_level"]
    sma_trend = ind["sma_trend"]
    exit_level = ind["exit_level"]

    raw_setup = (close > breakout_level) & (close > sma_trend)
    raw_setup = raw_setup.fillna(False)

    exit_trigger = (close < exit_level).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    raw_setup_arr = raw_setup.values
    exit_trigger_arr = exit_trigger.values

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_trigger_arr[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_setup_arr[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits