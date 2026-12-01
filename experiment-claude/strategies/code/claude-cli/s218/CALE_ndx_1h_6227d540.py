import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_final": (1, 5, "int"),
    "n_inicio": (1, 5, "int"),
    "close_hour": (0, 23, "int"),
}


def _busday_position(date_index):
    # Función pura: para cada fecha calcula su posición en sesiones de negocio
    # (lun-vie) dentro de SU PROPIO mes, usando solo esa fecha (calendario
    # gregoriano), nunca otras filas del dataframe.
    ts = pd.DatetimeIndex(date_index)
    month_start = ts.to_period("M").to_timestamp()
    dim = ts.days_in_month
    month_end = month_start + pd.to_timedelta(dim - 1, unit="D")

    d_arr = ts.values.astype("datetime64[D]")
    start_arr = month_start.values.astype("datetime64[D]")
    end_arr = month_end.values.astype("datetime64[D]")

    n_from_start = np.busday_count(start_arr, d_arr + np.timedelta64(1, "D")).astype(float)
    n_to_end = np.busday_count(d_arr, end_arr + np.timedelta64(1, "D")).astype(float)
    return n_from_start, n_to_end


def indicators(df, n_final, n_inicio, close_hour):
    dates = df.index.normalize()

    # Posición de la barra actual dentro de su propio mes (calendario ya
    # transcurrido + fecha de la barra actual, nada más).
    n_from_start, n_to_end = _busday_position(dates)

    # "Próxima sesión de negocio" calculada solo por aritmética de calendario
    # a partir de la fecha de la barra actual (fines de semana conocidos de
    # antemano, no requiere observar ninguna fila futura del dataframe).
    d_arr = dates.values.astype("datetime64[D]")
    next_bd = np.busday_offset(d_arr, 1, roll="forward")
    next_dates = pd.DatetimeIndex(next_bd)
    n_from_start_next, n_to_end_next = _busday_position(next_dates)

    hour = df.index.hour.values.astype(float)
    is_close_bar = (hour == close_hour).astype(float)

    in_window_next = (
        (n_to_end_next <= float(n_final)) | (n_from_start_next <= float(n_inicio))
    ).astype(float)

    out = pd.DataFrame(
        {
            "n_from_start": n_from_start,
            "n_to_end": n_to_end,
            "n_from_start_next": n_from_start_next,
            "n_to_end_next": n_to_end_next,
            "hour": hour,
            "is_close_bar": is_close_bar,
            "in_window_next": in_window_next,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_final, n_inicio, close_hour):
    ind = indicators(df, n_final, n_inicio, close_hour)

    is_close_bar = ind["is_close_bar"] > 0.5
    window_next = ind["in_window_next"] > 0.5

    # Entrada: barra de cierre de sesión cuya SIGUIENTE sesión (determinada
    # solo por calendario a partir de la fecha de esta barra) cae en la
    # ventana turn-of-month.
    entries = (is_close_bar & window_next).fillna(False)

    # Salida: en la barra de cierre de sesión, se vende si la sesión anterior
    # (barra de cierre previa, información ya pasada) generó una entrada.
    # Esto implementa la tenencia de exactamente una sesión y permite el
    # encadenamiento cuando varias sesiones seguidas están en la ventana.
    exits = pd.Series(False, index=df.index)
    close_positions = df.index[is_close_bar]
    if len(close_positions) > 0:
        entries_at_close = entries.loc[close_positions]
        prev_entry = entries_at_close.shift(1).fillna(False).astype(bool)
        exits.loc[close_positions] = prev_entry.values

    entries = entries.astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits