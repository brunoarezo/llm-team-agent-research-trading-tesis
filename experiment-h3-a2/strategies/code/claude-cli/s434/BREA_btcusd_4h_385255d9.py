import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "break_bars": (40, 400, "int"),
    "exit_bars": (8, 60, "int"),
    "atr_bars": (10, 60, "int"),
    "stop_atr": (1.5, 7.0, "float"),
}


def indicators(df, break_bars, exit_bars, atr_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Máximo de cierres de base larga, excluyendo la barra actual para la
    # comparación de ruptura (se compara close actual contra el max previo).
    entry_channel_prev = close.shift(1).rolling(break_bars - 1, min_periods=break_bars - 1).max()
    # Máximo de cierres incluyendo la barra actual (para referencia continua).
    entry_channel_incl = close.rolling(break_bars, min_periods=break_bars).max()

    # Canal de salida: mínimo de cierres recientes (más corto), excluyendo
    # la barra actual para no mirar el propio cierre que se está evaluando.
    exit_channel_prev = close.shift(1).rolling(exit_bars - 1, min_periods=exit_bars - 1).min()

    # ATR clásico (Wilder-like via rolling mean de True Range), usando solo
    # datos hasta la barra actual.
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_bars, min_periods=atr_bars).mean()

    # Máximo de cierres "corriente" (running max) desde que se inició una
    # racha de ruptura — aproximado como el máximo de cierres visto hasta
    # la barra actual dentro de una ventana expandida controlada por
    # break_bars (solo pasado, sin look-ahead). Se usa como referencia para
    # el stop ATR por debajo del máximo de cierres acumulado.
    running_close_max = close.cummax()

    out = pd.DataFrame({
        "close": close,
        "entry_channel_prev": entry_channel_prev,
        "entry_channel_incl": entry_channel_incl,
        "exit_channel_prev": exit_channel_prev,
        "atr": atr,
        "running_close_max": running_close_max,
        "stop_level": running_close_max - stop_atr * atr,
    }, index=df.index)

    return out


def generate_signals(df, break_bars, exit_bars, atr_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_bars, min_periods=atr_bars).mean()

    entry_channel_prev = close.shift(1).rolling(break_bars - 1, min_periods=break_bars - 1).max()
    exit_channel_prev = close.shift(1).rolling(exit_bars - 1, min_periods=exit_bars - 1).min()

    entries = (close > entry_channel_prev) & entry_channel_prev.notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    max_close_since_entry = np.nan

    close_vals = close.values
    exit_ch_vals = exit_channel_prev.values
    atr_vals = atr.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            max_close_since_entry = max(max_close_since_entry, close_vals[i])
            stop_level = max_close_since_entry - stop_atr * atr_vals[i] if not math.isnan(atr_vals[i]) else -np.inf
            donchian_exit = (not math.isnan(exit_ch_vals[i])) and (close_vals[i] < exit_ch_vals[i])
            stop_exit = close_vals[i] < stop_level
            if donchian_exit or stop_exit:
                exits.iloc[i] = True
                in_position = False
                max_close_since_entry = np.nan
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            max_close_since_entry = close_vals[i]

    return entries, exits