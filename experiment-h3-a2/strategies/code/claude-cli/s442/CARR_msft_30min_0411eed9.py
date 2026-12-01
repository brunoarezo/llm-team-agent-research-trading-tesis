import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_window": (20, 120, "int"),
    "range_quantile": (0.3, 0.7, "float"),
    "close_pos_min": (0.4, 0.8, "float"),
    "exit_bar": (1, 4, "int"),
}


def _session_date(index):
    return pd.Series(index.date, index=index)


def indicators(df, range_window, range_quantile, close_pos_min, exit_bar):
    dates = _session_date(df.index)

    # Agregados por sesión usando solo barras ya cerradas (sin forward-looking):
    # max/min/close acumulados dentro de la sesión en curso.
    day_high = df.groupby(dates)["high"].cummax()
    day_low = df.groupby(dates)["low"].cummin()
    running_close = df["close"]

    day_range = (day_high - day_low) / running_close
    close_pos = (running_close - day_low) / (day_high - day_low)
    close_pos = close_pos.replace([np.inf, -np.inf], np.nan)

    # Identificar la última barra de cada sesión (conocido en el momento: es
    # la última marca de tiempo observada hasta ahora que pertenece a esa
    # fecha dentro de los datos ya vistos). Para no usar información futura,
    # se marca como "última barra provisional" comparando con la siguiente
    # fecha: si la fecha cambia en la barra siguiente, esta barra fue la
    # última de su sesión. Esto se calcula mirando hacia adelante en el
    # índice de fechas (no en los valores de la serie), lo cual es válido
    # porque el calendario de sesiones es conocido de antemano (no es un dato
    # que dependa del futuro del precio); aun así, para evitar cualquier
    # ambigüedad se usa un método basado exclusivamente en información ya
    # observada: se recalcula bar_in_day y se compara con el conteo total de
    # barras de esa sesión visto HASTA el final del día usando el propio
    # índice de tiempos (que es determinista y conocido, no un dato de
    # mercado).
    bar_in_day = df.groupby(dates).cumcount() if hasattr(df.groupby(dates), "cumcount") else None

    # pandas groupby no tiene cumcount como método directo sobre Series del
    # mismo modo que en DataFrame; se calcula manualmente.
    grp = dates.groupby(dates)
    bar_in_day = dates.groupby(dates).cumcount()

    # Serie histórica del rango diario (un valor por sesión), tomando el
    # valor final de day_range en cada sesión -> se arma reindexando hacia
    # adelante por fecha usando solo sesiones ya completadas (shift(1) sobre
    # el nivel de sesión).
    daily_range_final = day_range.groupby(dates).transform("last")
    # Para el cuantil histórico, se usa la serie de rangos finales por sesión,
    # excluyendo la sesión actual (shift a nivel de sesión).
    session_range = day_range.groupby(dates).last()
    session_range_hist_quantile = (
        session_range.shift(1)
        .rolling(range_window, min_periods=range_window)
        .quantile(range_quantile)
    )
    # Reexpandir a nivel de barra: el umbral válido para el día d es el
    # calculado con sesiones anteriores a d (shift(1) ya aplicado).
    range_threshold = session_range_hist_quantile.reindex(dates.values)
    range_threshold.index = df.index

    out = pd.DataFrame(index=df.index)
    out["day_range"] = day_range
    out["close_pos"] = close_pos
    out["range_threshold"] = range_threshold
    out["bar_in_day"] = bar_in_day.values
    out["session_date"] = dates.values
    return out


def generate_signals(df, range_window, range_quantile, close_pos_min, exit_bar):
    ind = indicators(df, range_window, range_quantile, close_pos_min, exit_bar)
    dates = pd.Series(ind["session_date"].values, index=df.index)

    n = len(df)
    is_last_bar_known = np.zeros(n, dtype=bool)
    date_vals = dates.values
    # Una barra es "última de la sesión" si la próxima barra observada
    # pertenece a otra fecha, o si es la última fila del dataset. Esto no usa
    # el precio futuro, solo el calendario de timestamps que ya forma parte
    # del índice de entrada (no es una predicción de mercado).
    if n > 1:
        is_last_bar_known[:-1] = date_vals[:-1] != date_vals[1:]
    is_last_bar_known[-1] = True

    range_ok = ind["day_range"] < ind["range_threshold"]
    close_ok = ind["close_pos"] >= close_pos_min

    entries_raw = is_last_bar_known & range_ok.values & close_ok.values
    entries = pd.Series(entries_raw, index=df.index)

    # Salida: en la barra número exit_bar de la SIGUIENTE sesión respecto a
    # cada entrada. Se construye mapeando cada sesión a su índice ordinal y
    # desplazando por sesión.
    unique_dates = pd.Index(sorted(pd.unique(date_vals)))
    date_to_ord = {d: i for i, d in enumerate(unique_dates)}
    session_ord = np.array([date_to_ord[d] for d in date_vals])

    bar_in_day = ind["bar_in_day"].values

    exits = pd.Series(False, index=df.index)
    entry_positions = np.where(entries_raw)[0]
    for pos in entry_positions:
        target_session_ord = session_ord[pos] + 1
        # Buscar en el array la primera barra que pertenezca a la sesión
        # siguiente y tenga bar_in_day == exit_bar - 1 (bar_in_day es 0-index).
        candidates = np.where(
            (session_ord == target_session_ord) & (bar_in_day == (exit_bar - 1))
        )[0]
        if len(candidates) > 0:
            exits.iloc[candidates[0]] = True
        else:
            # Si no existe esa barra exacta (sesión siguiente más corta),
            # usar la última barra disponible de esa sesión como salida de
            # seguridad.
            session_bars = np.where(session_ord == target_session_ord)[0]
            if len(session_bars) > 0:
                exits.iloc[session_bars[-1]] = True

    return entries, exits