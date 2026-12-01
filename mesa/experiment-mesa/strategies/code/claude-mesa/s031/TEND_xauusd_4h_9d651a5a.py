import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "m": (3, 8, "int"),
    "w": (8, 32, "int"),
    "q": (0.65, 0.95, "float"),
    "h": (3, 14, "int"),
}


def indicators(df, m, w, q, h):
    low = df["low"]
    high = df["high"]
    close = df["close"]

    # Mínimo del bloque reciente de m barras cerradas (incluye la barra actual
    # como última barra cerrada en el momento de evaluar).
    recent_block_min = low.rolling(window=m, min_periods=m).min()

    # Mínimo del bloque inmediatamente anterior, disjunto, también de m barras.
    prev_block_min = recent_block_min.shift(m)

    # Rango de la ventana w (para la condición (i) y (ii)).
    window_high = high.rolling(window=w, min_periods=w).max()
    window_low = low.rolling(window=w, min_periods=w).min()
    window_range = window_high - window_low

    # Ascenso material exigido entre bloques: 10% del rango de la ventana w.
    material_margin = 0.10 * window_range
    ascent = recent_block_min - (prev_block_min + material_margin)

    # Nivel de empuje requerido por q sobre el rango de la ventana w.
    breakout_level = window_low + q * window_range
    breakout_margin = close - breakout_level

    out = pd.DataFrame(index=df.index)
    out["recent_block_min"] = recent_block_min
    out["prev_block_min"] = prev_block_min
    out["window_range"] = window_range
    out["material_margin"] = material_margin
    out["ascent"] = ascent
    out["breakout_level"] = breakout_level
    out["breakout_margin"] = breakout_margin
    return out


def generate_signals(df, m, w, q, h):
    close = df["close"]
    ind = indicators(df, m, w, q, h)

    # No se opera la barra de las 00:00 del bróker (hora de la barra de decisión).
    tradable = pd.Series(True, index=df.index)
    try:
        hours = df.index.hour
        tradable = pd.Series(hours != 0, index=df.index)
    except AttributeError:
        tradable = pd.Series(True, index=df.index)

    cond_ascenso = ind["ascent"] > 0
    cond_breakout = ind["breakout_margin"] >= 0

    raw_entry = cond_ascenso & cond_breakout & tradable
    raw_entry = raw_entry.fillna(False)

    recent_block_min = ind["recent_block_min"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    stop_level = -np.inf
    pending_exit = False  # salida pospuesta por caer en barra de las 00:00

    raw_entry_arr = raw_entry.to_numpy()
    recent_block_min_arr = recent_block_min.to_numpy()
    close_arr = close.to_numpy()
    tradable_arr = tradable.to_numpy()

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            hit_time_stop = bars_since_entry >= h
            hit_level_stop = close_arr[i] < stop_level if not math.isnan(stop_level) else False
            should_exit = hit_time_stop or hit_level_stop or pending_exit

            if should_exit:
                if tradable_arr[i]:
                    exits[i] = True
                    in_position = False
                    bars_since_entry = 0
                    stop_level = -np.inf
                    pending_exit = False
                else:
                    # barra de las 00:00: posponer la ejecución a la próxima
                    # barra operable (04:00).
                    pending_exit = True
            # mientras haya posición abierta no se evalúan nuevas entradas
            continue

        if raw_entry_arr[i]:
            entries[i] = True
            in_position = True
            bars_since_entry = 0
            level = recent_block_min_arr[i]
            stop_level = level if not np.isnan(level) else -np.inf
            pending_exit = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits