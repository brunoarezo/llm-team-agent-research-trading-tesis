import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 60, "int"),
    "k_rango": (0.5, 1.5, "float"),
    "hold_bars": (4, 16, "int"),
    "session_end_hour": (16, 20, "int"),
    "session_start_hour": (3, 10, "int"),
}


def _session_range_series(df, session_end_hour):
    """
    Para cada barra que es el CIERRE de una sesión (hora == session_end_hour),
    calcula el rango (max-min) de esa sesion usando solo barras ya cerradas
    hasta e incluyendo la barra actual. Para el resto de barras, NaN.
    """
    hours = df.index.hour
    dates = df.index.normalize()

    # id de sesion: agrupamos por fecha calendario de la barra (aprox de sesion)
    session_id = pd.Series(dates, index=df.index)

    # maximo y minimo acumulados dentro de cada sesion (solo con barras pasadas)
    grp = df.groupby(session_id)
    running_high = grp["high"].cummax()
    running_low = grp["low"].cummin()
    running_range = running_high - running_low

    is_session_close = (hours == session_end_hour)
    session_range_at_close = running_range.where(is_session_close)
    return session_range_at_close, is_session_close


def indicators(df, n_rango, k_rango, hold_bars, session_end_hour, session_start_hour):
    n_rango = int(n_rango)
    hold_bars = int(hold_bars)
    session_end_hour = int(session_end_hour)
    session_start_hour = int(session_start_hour)

    session_range_at_close, is_session_close = _session_range_series(df, session_end_hour)

    # Serie del rango de sesion cerrada, propagada hacia adelante (ffill) para
    # tener el ultimo rango de sesion COMPLETA conocido en cada barra.
    # Se desplaza una posicion para asegurarnos de usar solo sesiones ya
    # cerradas antes o en la barra actual (el valor en la barra de cierre ya
    # es válido porque se calculó con datos hasta esa misma barra, cerrada).
    last_closed_session_range = session_range_at_close.ffill()

    # Mediana movil de los ultimos n_rango rangos de sesion observados
    # (solo se actualiza en las barras de cierre de sesion, se mantiene
    # constante entre medias por ffill, sin mirar al futuro).
    range_history = session_range_at_close.dropna()
    median_range_hist = range_history.rolling(n_rango, min_periods=n_rango).median()
    median_range_full = median_range_hist.reindex(df.index).ffill()

    threshold = median_range_full * k_rango

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["session_range"] = last_closed_session_range
    out["median_range"] = median_range_full
    out["threshold"] = threshold
    out["is_session_close"] = is_session_close.astype(float)
    out["hour"] = hour.astype(float)
    return out


def generate_signals(df, n_rango, k_rango, hold_bars, session_end_hour, session_start_hour):
    n_rango = int(n_rango)
    hold_bars = int(hold_bars)
    session_end_hour = int(session_end_hour)
    session_start_hour = int(session_start_hour)

    ind = indicators(df, n_rango, k_rango, hold_bars, session_end_hour, session_start_hour)

    is_session_close = ind["is_session_close"] > 0.5
    session_range = ind["session_range"]
    threshold = ind["threshold"]

    valid = session_range.notna() & threshold.notna()

    entries = is_session_close & valid & (session_range < threshold)
    entries = entries.fillna(False)

    hour = df.index.hour
    is_session_open = pd.Series(hour == session_start_hour, index=df.index)

    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.values)
    n = len(df)

    for i in entry_idx:
        # Buscar la primera apertura de sesion siguiente dentro de hold_bars barras
        limit = min(i + hold_bars, n - 1)
        found = False
        for j in range(i + 1, limit + 1):
            if is_session_open.iloc[j]:
                exits.iloc[j] = True
                found = True
                break
        if not found:
            j = min(i + hold_bars, n - 1)
            exits.iloc[j] = True

    return entries, exits