import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_low": (10, 70, "int"),
    "reclaim_window": (1, 15, "int"),
    "exit_window": (3, 30, "int"),
}


def indicators(df, lookback_low, reclaim_window, exit_window):
    low = df["low"]
    high = df["high"]

    # L: minimo de los minimos de 'lookback_low' barras CERRADAS, calculado
    # sobre una ventana que termina 'reclaim_window' barras antes de la
    # actual (estrictamente anterior a la ventana de barrido).
    range_low = low.rolling(window=lookback_low, min_periods=lookback_low).min()
    L = range_low.shift(reclaim_window)

    # Minimo (y maximo asociado) dentro de las ultimas 'reclaim_window'
    # barras CERRADAS anteriores a la actual (sin incluirla).
    prev_low = low.shift(1)
    prev_high = high.shift(1)

    sweep_low = prev_low.rolling(window=reclaim_window, min_periods=1).min()

    low_vals = prev_low.values
    high_vals = prev_high.values
    n = len(low_vals)
    sweep_high_vals = np.full(n, np.nan)
    for i in range(n):
        start = max(0, i - reclaim_window + 1)
        window_low = low_vals[start:i + 1]
        window_high = high_vals[start:i + 1]
        if np.all(np.isnan(window_low)):
            continue
        idx = np.nanargmin(window_low)
        sweep_high_vals[i] = window_high[idx]
    sweep_high = pd.Series(sweep_high_vals, index=df.index)

    # Canal bajo de salida: minimo de los minimos de las ultimas
    # 'exit_window' barras CERRADAS anteriores a la actual.
    exit_low = low.rolling(window=exit_window, min_periods=exit_window).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["L"] = L
    out["sweep_low"] = sweep_low
    out["sweep_high"] = sweep_high
    out["exit_low"] = exit_low
    return out


def generate_signals(df, lookback_low, reclaim_window, exit_window):
    ind = indicators(df, lookback_low, reclaim_window, exit_window)
    close = df["close"]

    L = ind["L"]
    sweep_low = ind["sweep_low"]
    sweep_high = ind["sweep_high"]
    exit_low = ind["exit_low"]

    sweep_occurred = (sweep_low < L).fillna(False)
    reclaim_range = (close > L).fillna(False)
    reclaim_above_sweep_bar = (close > sweep_high).fillna(False)

    entries = (sweep_occurred & reclaim_range & reclaim_above_sweep_bar).astype(bool)

    exit_channel_break = (close < exit_low).fillna(False)
    invalidation = (close < sweep_low).fillna(False)

    exits = (exit_channel_break | invalidation).astype(bool)

    return entries, exits