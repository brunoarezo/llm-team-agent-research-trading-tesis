import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_min": (5, 20, "int"),
    "close_pos_min": (0.45, 0.85, "float"),
    "range_mult": (0.8, 2.0, "float"),
    "hold_bars": (2, 7, "int"),
}


def indicators(df, lookback_min, close_pos_min, range_mult, hold_bars):
    eps = 1e-9

    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low

    # Mínimo de las lookback_min barras previas (excluyendo la actual)
    prior_low_min = low.shift(1).rolling(window=lookback_min, min_periods=lookback_min).min()

    # Posición del cierre dentro de su propio rango
    close_pos = (close - low) / (bar_range + eps)

    # Media de rango de las últimas 20 barras (excluyendo la actual, para no mirar al futuro
    # respecto a la propia barra, aunque incluir la actual en una media de 20 no introduce
    # información futura; se usa shift(1) para ser estrictamente conservador)
    avg_range_20 = bar_range.shift(1).rolling(window=20, min_periods=20).mean()

    sweep = low < prior_low_min
    displacement = bar_range > (range_mult * avg_range_20)

    # Identificación de sesión regular y primera barra del día
    day = df.index.normalize() if hasattr(df.index, "normalize") else pd.Series(df.index).dt.normalize()
    day_series = pd.Series(day, index=df.index)
    is_first_bar_of_day = day_series != day_series.shift(1)

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["prior_low_min"] = prior_low_min
    out["close_pos"] = close_pos
    out["avg_range_20"] = avg_range_20
    out["sweep"] = sweep.astype(float)
    out["displacement"] = displacement.astype(float)
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(float)
    out["entry_high"] = high  # máximo de la barra de entrada, usado luego en salidas

    return out


def generate_signals(df, lookback_min, close_pos_min, range_mult, hold_bars):
    eps = 1e-9

    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, lookback_min, close_pos_min, range_mult, hold_bars)

    sweep = ind["sweep"] > 0.5
    displacement = ind["displacement"] > 0.5
    not_first_bar = ind["is_first_bar_of_day"] < 0.5
    close_pos_ok = ind["close_pos"] > close_pos_min

    valid_data = ind["prior_low_min"].notna() & ind["avg_range_20"].notna()

    entries = sweep & close_pos_ok & displacement & not_first_bar & valid_data
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    day = df.index.normalize() if hasattr(df.index, "normalize") else pd.Series(df.index).dt.normalize()
    day_series = pd.Series(day, index=df.index)

    entry_idx_list = np.where(entries.values)[0]

    for entry_i in entry_idx_list:
        entry_high = high.iloc[entry_i]
        entry_day = day_series.iloc[entry_i]

        exit_i = None
        # Recorremos hasta hold_bars barras después de la entrada
        for offset in range(1, hold_bars + 1):
            j = entry_i + offset
            if j >= n:
                exit_i = n - 1
                break

            # Si cambia el día antes de completar hold_bars, salir en la última barra
            # de la sesión (la barra previa al cambio de día)
            if day_series.iloc[j] != entry_day:
                exit_i = j - 1
                break

            # Objetivo de recuperación: cierre supera el máximo de la barra de entrada
            if close.iloc[j] > entry_high:
                exit_i = j
                break

            if offset == hold_bars:
                exit_i = j

        if exit_i is not None and exit_i < n and exit_i > entry_i:
            exits.iloc[exit_i] = True
        elif exit_i is not None and exit_i == entry_i:
            # Caso límite: no hay barra futura disponible, forzar salida en la misma barra siguiente si existe
            if entry_i + 1 < n:
                exits.iloc[entry_i + 1] = True

    return entries, exits