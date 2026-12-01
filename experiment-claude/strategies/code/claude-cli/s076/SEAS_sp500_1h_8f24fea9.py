import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "close_hour": (15, 22, "int"),
    "open_hour": (0, 8, "int"),
    "crash_thr": (1.0, 4.0, "float"),
    "vol_win": (10, 60, "int"),
}


def _session_return(df, close_hour, open_hour):
    """
    Devuelve, para cada barra, el retorno acumulado de la sesión de contado
    en curso: desde la primera barra de sesión (hora == open_hour, la barra
    posterior a la reapertura ya usada como referencia) hasta la barra
    actual, usando solo información pasada (cierre de la barra anterior a
    la sesión como base y cierre de cada barra dentro de sesión).
    """
    hours = df.index.hour
    is_session = pd.Series(False, index=df.index)
    # Sesión de contado: horas entre open_hour (exclusive, ya reabierta) y
    # close_hour (inclusive), sin asumir que open_hour < close_hour.
    if open_hour < close_hour:
        is_session = (hours > open_hour) & (hours <= close_hour)
    else:
        is_session = (hours > open_hour) | (hours <= close_hour)

    # Identificador de "jornada de sesión": cada vez que aparece una barra
    # de open_hour se abre una nueva jornada; se propaga hacia adelante.
    is_open_bar = hours == open_hour
    session_id = is_open_bar.cumsum()

    close = df["close"]
    # Precio base de cada jornada: el close de la barra de open_hour (la
    # primera tras la reapertura), propagado hacia adelante dentro de la
    # jornada, sin usar datos futuros.
    base_price = close.where(is_open_bar).groupby(session_id).transform(
        lambda s: s.ffill()
    )
    # En session_id == 0 (antes de la primera apertura observada) no hay base.
    session_ret = close / base_price - 1.0
    session_ret = session_ret.where(is_session & (session_id > 0))
    return session_ret, session_id, is_session


def indicators(df, close_hour, open_hour, crash_thr, vol_win):
    hours = df.index.hour

    session_ret, session_id, is_session = _session_return(df, close_hour, open_hour)

    is_close_bar = hours == close_hour
    is_open_bar = hours == open_hour

    # Retorno de sesión "final" del día: el último valor de session_ret
    # observado en la barra de cierre (close_hour) de esa jornada.
    close_session_ret = session_ret.where(is_close_bar)

    # Serie de retornos diarios de sesión, uno por jornada (indexado por
    # session_id), calculada solo con información ya cerrada hasta la
    # barra de cierre de cada jornada. Se propaga a todas las barras para
    # poder construir una volatilidad histórica sin mirar al futuro.
    daily_ret_by_session = close_session_ret.groupby(session_id).transform("first")

    # Para evaluar la volatilidad "de las últimas vol_win jornadas" en cada
    # barra de cierre, usamos únicamente jornadas ya completadas y cerradas
    # antes de la actual: construimos una serie por jornada (un valor por
    # session_id, tomado en su propia barra de cierre) y calculamos su
    # rolling std desplazada una jornada.
    per_session = close_session_ret.dropna()
    # per_session está indexada por fecha (una entrada por jornada), en
    # orden temporal creciente.
    vol_by_session = per_session.rolling(window=vol_win, min_periods=vol_win).std()
    vol_by_session_prev = vol_by_session.shift(1)  # excluye la jornada actual

    # Reindexamos esa volatilidad "hasta ayer" a todas las barras de cierre.
    session_vol = pd.Series(np.nan, index=df.index)
    session_vol.loc[per_session.index] = vol_by_session_prev.values

    out = pd.DataFrame(index=df.index)
    out["session_ret"] = session_ret
    out["close_session_ret"] = close_session_ret
    out["session_vol_prev"] = session_vol
    out["is_close_bar"] = is_close_bar.astype(float)
    out["is_open_bar"] = is_open_bar.astype(float)
    out["z_crash"] = close_session_ret / session_vol.replace(0.0, np.nan)
    return out


def generate_signals(df, close_hour, open_hour, crash_thr, vol_win):
    ind = indicators(df, close_hour, open_hour, crash_thr, vol_win)

    is_close_bar = ind["is_close_bar"] == 1.0
    is_open_bar = ind["is_open_bar"] == 1.0

    z = ind["z_crash"]
    # Filtro de pánico: excluir jornadas cuyo retorno de sesión cae por
    # debajo de -crash_thr desviaciones típicas (calculadas solo con
    # jornadas pasadas). Si aún no hay historial suficiente (NaN), no se
    # filtra (se permite la entrada) porque no hay evidencia de pánico.
    is_crash = z < -crash_thr
    is_crash = is_crash.fillna(False)

    entries = is_close_bar & (~is_crash)
    exits = is_open_bar

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits