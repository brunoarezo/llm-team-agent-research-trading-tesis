import pandas as pd
import numpy as np

PARAM_SPACE = {
    "session_start_hour": (6, 10, "int"),
    "session_end_hour": (19, 23, "int"),
    "pos_max": (0.2, 0.5, "float"),
    "min_range_mult": (0.5, 1.2, "float"),
    "lookback_days": (10, 40, "int"),
}


def _session_stats(df, session_start_hour, session_end_hour):
    """Para cada barra que cierra la sesión (hour == session_end_hour),
    calcula el rango de la sesión liquida de ese dia natural y la
    posicion del cierre dentro de ese rango. Todo con datos hasta esa
    misma barra inclusive (sin mirar al futuro)."""
    idx = df.index
    hours = idx.hour
    days = idx.normalize()

    in_session = (hours >= session_start_hour) & (hours <= session_end_hour)

    high = df["high"].where(in_session)
    low = df["low"].where(in_session)

    # Agrupamos por dia natural: max/min acumulados dentro del bloque de sesion.
    grp = pd.Series(days, index=idx)
    session_high = high.groupby(grp).cummax()
    session_low = low.groupby(grp).cummin()

    session_range = session_high - session_low
    pos_in_range = (df["close"] - session_low) / session_range.replace(0, np.nan)

    return session_range, pos_in_range, in_session


def indicators(df, session_start_hour, session_end_hour, pos_max, min_range_mult, lookback_days):
    session_range, pos_in_range, in_session = _session_stats(
        df, session_start_hour, session_end_hour
    )

    is_close_bar = (df.index.hour == session_end_hour)

    # Rango de sesion solo valido en la barra de cierre de sesion; el resto NaN.
    range_at_close = session_range.where(is_close_bar)
    pos_at_close = pos_in_range.where(is_close_bar)

    # Mediana movil del rango de sesion sobre las ultimas lookback_days
    # observaciones validas (una por dia), usando solo valores pasados.
    range_series_days_only = range_at_close.dropna()
    median_range_days_only = range_series_days_only.rolling(
        window=lookback_days, min_periods=max(3, lookback_days // 2)
    ).median()
    # Alinear de vuelta al indice completo (ffill: el ultimo valor calculado
    # en una barra de cierre de sesion pasada, nunca futura).
    median_range = median_range_days_only.reindex(df.index).ffill()

    range_ratio = range_at_close / median_range.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["session_range"] = range_at_close
    out["pos_in_range"] = pos_at_close
    out["median_session_range"] = median_range
    out["range_ratio"] = range_ratio
    out["is_session_close_bar"] = is_close_bar
    out["is_session_start_bar"] = (df.index.hour == session_start_hour)
    return out


def generate_signals(df, session_start_hour, session_end_hour, pos_max, min_range_mult, lookback_days):
    ind = indicators(
        df, session_start_hour, session_end_hour, pos_max, min_range_mult, lookback_days
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_bar_positions = np.flatnonzero(ind["is_session_close_bar"].to_numpy())
    start_bar_positions = np.flatnonzero(ind["is_session_start_bar"].to_numpy())

    pos_vals = ind["pos_in_range"].to_numpy()
    ratio_vals = ind["range_ratio"].to_numpy()

    entry_signal = np.zeros(n, dtype=bool)
    for i in close_bar_positions:
        p = pos_vals[i]
        r = ratio_vals[i]
        if np.isnan(p) or np.isnan(r):
            continue
        if (p <= pos_max) and (r >= min_range_mult):
            entry_signal[i] = True

    entries_arr = entry_signal
    exits_arr = np.zeros(n, dtype=bool)

    # Para cada entrada en una barra de cierre de sesion, buscar la
    # siguiente barra de apertura de sesion (session_start_hour) en el
    # futuro estrictamente posterior -> esa es la barra de salida.
    entry_idx_list = np.flatnonzero(entries_arr)
    start_bar_positions_sorted = start_bar_positions  # ya ordenado, indice creciente

    for i in entry_idx_list:
        # buscar el primer start_bar_position > i
        j = np.searchsorted(start_bar_positions_sorted, i, side="right")
        if j < len(start_bar_positions_sorted):
            exit_pos = start_bar_positions_sorted[j]
            exits_arr[exit_pos] = True
        else:
            # no hay barra de apertura futura disponible en los datos:
            # no se puede cerrar correctamente, se anula la entrada
            entries_arr[i] = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits