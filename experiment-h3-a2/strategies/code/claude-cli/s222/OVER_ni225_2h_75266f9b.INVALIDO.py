import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "close_hour": (12, 16, "int"),
    "reopen_hour": (0, 4, "int"),
    "bars_day": (4, 10, "int"),
    "range_mult": (0.6, 1.6, "float"),
}


def _prev_day_range_and_median(df, bars_day):
    """Rango de la jornada previa completa y cerrada, y su mediana
    sobre las ultimas 20 jornadas, usando solo barras ya cerradas.

    Para cada barra i, se toman las 'bars_day' barras cerradas
    inmediatamente anteriores (shift(1) para excluir la barra actual)
    como la 'jornada previa'. El rango de esa jornada es max-min sobre
    esa ventana. La mediana se calcula sobre las jornadas anteriores
    (ventana deslizante de 20 valores de rango, tambien desplazada).
    """
    high_closed = df["high"].shift(1)
    low_closed = df["low"].shift(1)

    day_high = high_closed.rolling(window=bars_day, min_periods=bars_day).max()
    day_low = low_closed.rolling(window=bars_day, min_periods=bars_day).min()
    day_range = day_high - day_low

    # Mediana de las ultimas 20 jornadas ya conocidas (excluyendo la actual,
    # que ya esta construida solo con datos pasados; usamos shift(bars_day)
    # para comparar contra jornadas anteriores no solapadas en su mayoria).
    median_range = day_range.shift(bars_day).rolling(window=20, min_periods=10).median()

    return day_range, median_range


def indicators(df, close_hour, reopen_hour, bars_day, range_mult):
    hour = df.index.hour

    day_range, median_range = _prev_day_range_and_median(df, bars_day)

    ratio = day_range / median_range.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["is_close_bar"] = (hour == close_hour).astype(int)
    out["is_reopen_bar"] = (hour == reopen_hour).astype(int)
    out["prev_day_range"] = day_range
    out["median_range_20d"] = median_range
    out["range_ratio"] = ratio
    out["contained_range"] = (ratio < range_mult).astype(float)

    return out


def generate_signals(df, close_hour, reopen_hour, bars_day, range_mult):
    hour = df.index.hour

    day_range, median_range = _prev_day_range_and_median(df, bars_day)
    ratio = day_range / median_range.replace(0, np.nan)

    is_close_bar = (hour == close_hour)
    is_reopen_bar = (hour == reopen_hour)

    contained = ratio < range_mult

    entries = is_close_bar & contained
    exits = is_reopen_bar

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits