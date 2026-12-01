import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_th": (-0.03, 0.03, "float"),
    "range_mult": (0.5, 2.5, "float"),
    "range_window": (10, 40, "int"),
    "exit_bar": (1, 6, "int"),
}


def _session_maps(df):
    """Devuelve estructuras auxiliares de sesión, todas calculadas solo con
    la barra actual y barras pasadas (o metadatos de calendario)."""
    dates = df.index.normalize()
    dates_series = pd.Series(dates, index=df.index)
    hours = df.index.hour

    # Metadatos de calendario (no dependen del precio, no son look-ahead):
    # el vendor de datos entrega solo barras de sesión regular, así que la
    # hora mínima/máxima observada en todo el índice define de forma fija
    # el horario de la sesión (igual que saber que el mercado abre/cierra
    # a cierta hora, algo conocido de antemano en trading real).
    first_hour = int(hours.min())
    last_hour = int(hours.max())

    is_first_bar = hours == first_hour
    is_last_bar = hours == last_hour

    # Posición (1-indexada) de la barra dentro de su sesión: usa solo
    # barras pasadas y la actual del mismo día -> seguro.
    position_in_day = df.groupby(dates).cumcount() + 1

    # Apertura del día: valor de la primera barra, disponible desde que
    # esa barra ocurre -> seguro para todas las barras del mismo día.
    daily_open = df.groupby(dates)["open"].transform("first")

    # Rango acumulado del día hasta la barra actual (incluida): usa solo
    # pasado+presente del propio día -> seguro. En la última barra del día
    # coincide con el rango total de la sesión.
    day_high_so_far = df.groupby(dates)["high"].cummax()
    day_low_so_far = df.groupby(dates)["low"].cummin()
    day_range_so_far = day_high_so_far - day_low_so_far

    day_ret_so_far = df["close"] / daily_open - 1.0

    return dates, dates_series, is_first_bar, is_last_bar, position_in_day, day_ret_so_far, day_range_so_far


def indicators(df, ret_th, range_mult, range_window, exit_bar):
    (
        dates,
        dates_series,
        is_first_bar,
        is_last_bar,
        position_in_day,
        day_ret_so_far,
        day_range_so_far,
    ) = _session_maps(df)

    # Rango completo por día calendario (agregación a nivel diario, no por
    # barra), usado únicamente para construir el promedio de días PREVIOS.
    daily = df.groupby(dates).agg(day_high=("high", "max"), day_low=("low", "min"))
    daily_range = daily["day_high"] - daily["day_low"]

    # Promedio de range_window días, desplazado un día hacia adelante en el
    # tiempo (shift(1) = usa solo días anteriores, nunca el día en curso).
    avg_range_daily = daily_range.rolling(range_window, min_periods=range_window).mean().shift(1)

    avg_range_bar = dates_series.map(avg_range_daily)

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first_bar.astype(int)
    out["is_last_bar"] = is_last_bar.astype(int)
    out["position_in_day"] = position_in_day
    out["day_ret_so_far"] = day_ret_so_far
    out["day_range_so_far"] = day_range_so_far
    out["avg_range_bar"] = avg_range_bar
    out["range_ratio"] = day_range_so_far / avg_range_bar
    return out


def generate_signals(df, ret_th, range_mult, range_window, exit_bar):
    ind = indicators(df, ret_th, range_mult, range_window, exit_bar)

    is_last_bar = ind["is_last_bar"].astype(bool)
    weak_day = ind["day_ret_so_far"] < ret_th
    wide_range = ind["day_range_so_far"] > (range_mult * ind["avg_range_bar"])

    entries = (is_last_bar & weak_day & wide_range).fillna(False).astype(bool)

    exits = (ind["position_in_day"] == exit_bar).fillna(False).astype(bool)

    return entries, exits