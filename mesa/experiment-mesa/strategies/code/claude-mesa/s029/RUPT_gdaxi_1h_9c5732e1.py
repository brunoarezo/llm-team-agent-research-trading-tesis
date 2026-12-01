import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (20, 70, "int"),
    "rank": (2, 5, "int"),
    "hold": (40, 140, "int"),
}

CONTINUOUS_HOURS = {10, 11, 12, 13, 14, 15, 16, 17}
MAX_HOLD = 170


def _rank_level(close, n, rank):
    # rank-esimo valor mas alto de las ultimas n barras (excluyendo la actual)
    def kth_largest(window):
        if len(window) < n:
            return np.nan
        arr = np.sort(window.values)[::-1]
        idx = rank - 1
        if idx >= len(arr):
            return np.nan
        return arr[idx]

    shifted = close.shift(1)
    level = shifted.rolling(window=n, min_periods=n).apply(kth_largest, raw=False)
    return level


def indicators(df, n, rank, hold):
    close = df["close"]

    nivel = _rank_level(close, n, rank)

    stop_window = 3 * n
    stop_min = close.shift(1).rolling(window=stop_window, min_periods=stop_window).min()

    hour = df.index.hour
    is_continuous = pd.Series(np.isin(hour, list(CONTINUOUS_HOURS)), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["nivel"] = nivel
    out["stop_min"] = stop_min
    out["is_continuous"] = is_continuous
    out["close"] = close
    return out


def generate_signals(df, n, rank, hold):
    close = df["close"]
    n_bars = len(df)

    ind = indicators(df, n, rank, hold)
    nivel = ind["nivel"]
    is_continuous = ind["is_continuous"].values

    hold_capped = min(hold, MAX_HOLD)
    stop_window = 3 * n

    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    close_vals = close.values
    nivel_vals = nivel.values

    in_position = False
    entry_idx = -1
    stop_level = np.nan

    i = 0
    while i < n_bars:
        if not in_position:
            # Condicion de entrada: barra de decision dentro de sesion continua
            if is_continuous[i] and not np.isnan(nivel_vals[i]) and close_vals[i] > nivel_vals[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                # Stop estructural: minimo de cierres de 3n barras previas a la entrada
                start = entry_idx - stop_window
                if start >= 0:
                    stop_level = close_vals[start:entry_idx].min()
                else:
                    stop_level = -np.inf
        else:
            bars_held = i - entry_idx
            hold_due = bars_held >= hold_capped
            stop_due = (not np.isnan(stop_level)) and (close_vals[i] < stop_level)
            hard_cap_due = bars_held >= MAX_HOLD

            if (hold_due or stop_due or hard_cap_due):
                if is_continuous[i]:
                    exits[i] = True
                    in_position = False
                    entry_idx = -1
                    stop_level = np.nan
                # si no es sesion continua, se posterga: se sigue evaluando
                # en la siguiente barra, pero si ya se llego al tope duro
                # de MAX_HOLD, forzamos salida en la primera barra continua
                # disponible aunque hold/stop ya estuvieran marcados antes.
        i += 1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s