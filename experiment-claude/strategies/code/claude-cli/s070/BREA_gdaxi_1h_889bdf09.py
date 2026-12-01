import numpy as np
import pandas as pd

PARAM_SPACE = {
    "entry_lookback": (60, 200, "int"),   # N: ruptura del canal alto, ~120 (5 sesiones de 1h*24? ajustado a horas de sesión)
    "trend_ma": (200, 600, "int"),        # M: media larga de tendencia, ~400
    "exit_lookback": (20, 80, "int"),     # K: canal opuesto (más corto) para salida, ~40
    "hold_max": (120, 400, "int"),        # hold_max: barras máximas en posición, ~240
}


def indicators(df, entry_lookback, trend_ma, exit_lookback, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal superior: máximo de 'entry_lookback' barras, excluyendo la barra actual (shift(1)).
    upper_channel = high.rolling(window=entry_lookback, min_periods=entry_lookback).max().shift(1)

    # Canal inferior (opuesto, más corto): mínimo de 'exit_lookback' barras, excluyendo la actual.
    lower_channel = low.rolling(window=exit_lookback, min_periods=exit_lookback).min().shift(1)

    # Media móvil de tendencia (usa la barra actual ya cerrada, sin adelantar información).
    trend_sma = close.rolling(window=trend_ma, min_periods=trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["upper_channel"] = upper_channel
    out["lower_channel"] = lower_channel
    out["trend_sma"] = trend_sma
    return out


def generate_signals(df, entry_lookback, trend_ma, exit_lookback, hold_max):
    ind = indicators(df, entry_lookback, trend_ma, exit_lookback, hold_max)
    close = df["close"]

    raw_entry_bool = (close > ind["upper_channel"]) & (close > ind["trend_sma"])
    raw_exit_bool = close < ind["lower_channel"]

    # Convertir a arrays booleanos NUEVOS (no vistas de solo lectura de pandas).
    raw_entry = np.asarray(raw_entry_bool.fillna(False).to_numpy(), dtype=bool).copy()
    raw_exit_channel = np.asarray(raw_exit_bool.fillna(False).to_numpy(), dtype=bool).copy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if raw_exit_channel[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits