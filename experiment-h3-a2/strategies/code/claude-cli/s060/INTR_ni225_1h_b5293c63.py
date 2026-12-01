import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "rango_barras": (1, 4, "int"),
    "hora_inicio": (10, 15, "int"),
    "hora_cierre": (18, 23, "int"),
    "hold_max": (3, 10, "int"),
}


def _session_id(index, hora_inicio):
    # Identifica cada jornada de sesión americana: un nuevo id cada vez
    # que la hora local UTC cruza hora_inicio.
    hours = index.hour
    dates = index.normalize()
    session_date = dates.where(hours >= hora_inicio, dates - pd.Timedelta(days=1))
    return session_date


def indicators(df, rango_barras, hora_inicio, hora_cierre, hold_max):
    idx = df.index
    session = _session_id(idx, hora_inicio)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    n = len(df)
    bar_in_session = np.zeros(n, dtype=int)
    or_high = np.full(n, np.nan)
    or_low = np.full(n, np.nan)

    sess_vals = session.values
    high_vals = high.values
    low_vals = low.values

    # posición de la barra dentro de su jornada (0-indexado) y rango de
    # apertura acumulado (solo con barras ya cerradas, sin mirar al futuro).
    prev_sess = None
    pos = -1
    running_high = np.nan
    running_low = np.nan
    for i in range(n):
        s = sess_vals[i]
        if s != prev_sess:
            pos = 0
            running_high = np.nan
            running_low = np.nan
            prev_sess = s
        else:
            pos += 1

        bar_in_session[i] = pos

        # El rango de apertura se fija con las primeras rango_barras barras
        # YA CERRADAS de la jornada (barras con pos < rango_barras),
        # usando su valor en el momento en que esa barra se cierra.
        if pos < rango_barras:
            if np.isnan(running_high):
                running_high = high_vals[i]
                running_low = low_vals[i]
            else:
                running_high = max(running_high, high_vals[i])
                running_low = min(running_low, low_vals[i])
            # Mientras se forma el rango, aún no hay rango definitivo disponible
            or_high[i] = np.nan
            or_low[i] = np.nan
        else:
            or_high[i] = running_high
            or_low[i] = running_low

    out = pd.DataFrame(
        {
            "session_id": pd.factorize(sess_vals)[0],
            "bar_in_session": bar_in_session,
            "or_high": or_high,
            "or_low": or_low,
            "hour": idx.hour,
        },
        index=idx,
    )
    return out


def generate_signals(df, rango_barras, hora_inicio, hora_cierre, hold_max):
    ind = indicators(df, rango_barras, hora_inicio, hora_cierre, hold_max)

    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    session_id = ind["session_id"].values
    bar_in_session = ind["bar_in_session"].values
    or_high = ind["or_high"].values
    or_low = ind["or_low"].values
    hour = ind["hour"].values
    close_vals = close.values

    in_position = False
    entry_session = None
    entry_idx = -1
    stop_low = np.nan

    for i in range(n):
        # Si cambiamos de sesión y seguíamos en posición (no debería pasar,
        # pero por seguridad forzamos salida en la última barra de la sesión
        # anterior antes de continuar).
        if in_position and session_id[i] != entry_session:
            # ya se debió cerrar en la barra anterior; cerramos por seguridad
            exits.iloc[i - 1] = True
            in_position = False

        if not in_position:
            # Condición de entrada: rango de apertura ya definido (barra
            # posterior a las de formación del rango), dentro de la misma
            # jornada, close supera el máximo del rango, y todavía estamos
            # antes de la hora de cierre.
            if (
                bar_in_session[i] >= rango_barras
                and not np.isnan(or_high[i])
                and close_vals[i] > or_high[i]
                and hour[i] < hora_cierre
            ):
                entries.iloc[i] = True
                in_position = True
                entry_session = session_id[i]
                entry_idx = i
                stop_low = or_low[i]
                continue
        else:
            bars_held = i - entry_idx
            is_last_bar_of_session = (
                i == n - 1 or session_id[i + 1] != session_id[i]
            )
            hit_stop = close_vals[i] < stop_low
            hit_hold_max = bars_held >= hold_max
            about_to_close = hour[i] >= hora_cierre - 1 and (
                i == n - 1 or hour[i + 1] >= hora_cierre or session_id[i + 1] != session_id[i]
            )

            if hit_stop or hit_hold_max or is_last_bar_of_session or about_to_close:
                exits.iloc[i] = True
                in_position = False

    return entries, exits