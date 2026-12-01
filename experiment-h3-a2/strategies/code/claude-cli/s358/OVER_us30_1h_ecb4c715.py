import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_range": (1.0, 3.0, "float"),
    "n_days": (5, 30, "int"),
    "close_pos_thresh": (0.05, 0.4, "float"),
    "bars_per_session": (5, 9, "int"),
}


def _session_id(df):
    # Agrupa cada barra en su sesión (día de sesión) usando la fecha del índice.
    return pd.Series(df.index.date, index=df.index)


def indicators(df, k_range, n_days, close_pos_thresh, bars_per_session):
    session_id = _session_id(df)

    # Agregados por sesión calculados SOLO con información ya disponible dentro
    # de cada sesión hasta la barra actual (expanding), nunca con el rango final
    # completo del día salvo en la última barra conocida hasta el momento.
    grp = df.groupby(session_id)

    # high/low acumulados dentro de la sesión, barra a barra (no usan datos futuros:
    # en la barra t solo conocen el high/low desde el inicio de la sesión hasta t).
    session_high_running = grp["high"].cummax()
    session_low_running = grp["low"].cummin()
    session_range_running = session_high_running - session_low_running

    # Posición del close dentro del rango conocido de la sesión hasta la barra actual.
    close_position_in_range = (df["close"] - session_low_running) / session_range_running.replace(0, np.nan)

    # Número de barra dentro de la sesión (1 = primera barra de la sesión).
    bar_in_session = grp.cumcount() + 1

    # Rango final de cada sesión: solo se conoce con certeza en la ÚLTIMA barra de
    # la sesión (bar_in_session == bars_per_session). Usamos el running range, que
    # en esa barra coincide exactamente con el rango final de la sesión, sin mirar
    # hacia adelante.
    is_last_bar_session = (bar_in_session == bars_per_session)
    is_first_bar_session = (bar_in_session == 1)

    # Media de rangos de sesiones PREVIAS (no incluye la sesión en curso), calculada
    # solo a partir de sesiones ya cerradas. Construimos una serie con el rango final
    # de cada sesión, indexada por el último timestamp de esa sesión, y la propagamos
    # hacia adelante (shift normal, no center/bfill) para que en cualquier barra de la
    # sesión actual solo se vea la media de sesiones anteriores ya completadas.
    last_bar_range = session_range_running.where(is_last_bar_session)
    # Serie de rango final por sesión, solo con valor en la barra de cierre de sesión.
    completed_session_range = last_bar_range.groupby(session_id).transform("last")
    # Para evitar look-ahead: tomamos el rango de la sesión actual solo si YA pasó su
    # última barra; si no, usamos NaN y lo rellenamos con el histórico de sesiones
    # previas vía ffill sobre la serie de rangos "cerrados" en orden temporal.
    closed_range_series = last_bar_range.dropna()
    avg_prev_range = closed_range_series.rolling(window=n_days, min_periods=n_days).mean()
    # Reindexar (ffill) al índice completo del df: en cualquier barra, el último valor
    # disponible es el promedio de las n_days sesiones ya CERRADAS antes de ella
    # (porque closed_range_series solo tiene valores en barras de cierre de sesiones
    # pasadas, nunca de la sesión en curso).
    avg_prev_range_full = avg_prev_range.reindex(df.index, method="ffill")
    # Excluir la propia barra de cierre actual del promedio: desplazamos una posición
    # en el índice de barras para que el valor usado en la última barra de la sesión
    # actual sea el promedio hasta la sesión anterior (no incluye la sesión que recién
    # está cerrando en esta misma barra).
    avg_prev_range_full = avg_prev_range_full.shift(1)

    range_ratio = session_range_running / avg_prev_range_full.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["session_range_running"] = session_range_running
    out["close_position_in_range"] = close_position_in_range
    out["bar_in_session"] = bar_in_session
    out["is_last_bar_session"] = is_last_bar_session.astype(float)
    out["is_first_bar_session"] = is_first_bar_session.astype(float)
    out["avg_prev_range"] = avg_prev_range_full
    out["range_ratio"] = range_ratio
    return out


def generate_signals(df, k_range, n_days, close_pos_thresh, bars_per_session):
    ind = indicators(df, k_range, n_days, close_pos_thresh, bars_per_session)

    is_last_bar = ind["is_last_bar_session"] == 1.0
    is_first_bar = ind["is_first_bar_session"] == 1.0

    no_panic = ind["range_ratio"] <= k_range
    not_bottom_close = ind["close_position_in_range"] > close_pos_thresh

    entries = is_last_bar & no_panic & not_bottom_close & ind["avg_prev_range"].notna()
    exits = is_first_bar

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits