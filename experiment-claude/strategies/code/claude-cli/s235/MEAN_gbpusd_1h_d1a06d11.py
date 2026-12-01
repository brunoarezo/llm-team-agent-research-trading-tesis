import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini": (0, 20, "int"),
    "ventana": (1, 6, "int"),
    "N": (10, 60, "int"),
    "pct_low": (0.05, 0.45, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, hora_ini, ventana, N, pct_low, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango de referencia: mínimo y máximo de las últimas N barras YA CERRADAS
    # (se excluye la barra actual desplazando una posición antes de la ventana).
    roll_low = low.shift(1).rolling(N).min()
    roll_high = high.shift(1).rolling(N).max()

    rng = roll_high - roll_low
    # Posición del cierre actual dentro del rango previo (0 = extremo inferior).
    pct_position = (close - roll_low) / rng.replace(0.0, np.nan)

    # Rango (high-low) de la barra actual, y mediana del rango de las N barras previas.
    bar_range = high - low
    range_median = bar_range.shift(1).rolling(N).median()

    # Media móvil de N barras cerradas (incluye la barra actual, dato ya conocido
    # en el momento del cierre de esa barra).
    sma = close.rolling(N).mean()

    hour = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["roll_low"] = roll_low
    out["roll_high"] = roll_high
    out["pct_position"] = pct_position
    out["bar_range"] = bar_range
    out["range_median"] = range_median
    out["sma"] = sma
    out["hour"] = hour
    return out


def generate_signals(df, hora_ini, ventana, N, pct_low, hold_max):
    ind = indicators(df, hora_ini, ventana, N, pct_low, hold_max)

    close = df["close"]
    n = len(df)

    hora_ini_mod = int(hora_ini) % 24
    ventana_i = max(1, int(ventana))
    hour = ind["hour"].values
    # Ventana horaria [hora_ini, hora_ini+ventana) en UTC, con wrap-around 24h.
    offset = (hour - hora_ini_mod) % 24
    in_window = offset < ventana_i

    pct_position = ind["pct_position"].values
    bar_range = ind["bar_range"].values
    range_median = ind["range_median"].values
    sma = ind["sma"].values

    cond_low = pct_position <= pct_low
    cond_flow = bar_range > range_median
    valid = ~np.isnan(pct_position) & ~np.isnan(range_median) & ~np.isnan(sma)

    raw_entry = in_window & cond_low & cond_flow & valid

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    hold_max_i = max(1, int(hold_max))
    close_vals = close.values

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            recovered = valid[i] and (close_vals[i] >= sma[i])
            timed_out = bars_held >= hold_max_i
            if recovered or timed_out:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits