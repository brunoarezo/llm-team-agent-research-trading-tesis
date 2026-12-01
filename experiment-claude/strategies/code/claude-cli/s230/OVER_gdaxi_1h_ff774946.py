import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ret_max": (0.001, 0.05, "float"),
    "rango_mult": (0.3, 2.0, "float"),
    "n_sesiones": (5, 30, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}

_SESSION_START_HOUR = 9   # apertura fija de la sesion de contado europea
_SESSION_END_HOUR = 17    # cierre fijo de la sesion de contado europea (barra 17:00-17:30)
_ATR_PERIOD = 14          # ATR de sesion fijo en 14, tal como especifica la idea


def _session_id(df):
    return df.index.normalize()


def _session_frame(df):
    hour = df.index.hour
    sid = _session_id(df)

    session_open_running = df.groupby(sid)["open"].transform("first")
    session_high_running = df.groupby(sid)["high"].cummax()
    session_low_running = df.groupby(sid)["low"].cummin()
    session_range_running = session_high_running - session_low_running
    session_return_running = df["close"] / session_open_running - 1.0

    is_close_bar = hour == _SESSION_END_HOUR
    is_open_bar = hour == _SESSION_START_HOUR
    is_daytime = (hour >= _SESSION_START_HOUR) & (hour <= _SESSION_END_HOUR)

    return {
        "hour": hour,
        "session_open_running": session_open_running,
        "session_range_running": session_range_running,
        "session_return_running": session_return_running,
        "is_close_bar": is_close_bar,
        "is_open_bar": is_open_bar,
        "is_daytime": is_daytime,
    }


def indicators(df, ret_max, rango_mult, n_sesiones, stop_atr):
    sf = _session_frame(df)
    sid = _session_id(df)
    is_close_bar = sf["is_close_bar"]
    session_range_running = sf["session_range_running"]
    session_return_running = sf["session_return_running"]

    close_rows = df.index[is_close_bar]

    daily_high_full = df["high"].groupby(sid).cummax().loc[close_rows]
    daily_low_full = df["low"].groupby(sid).cummin().loc[close_rows]
    daily_range = daily_high_full - daily_low_full
    daily_close = df["close"].loc[close_rows]
    prev_close = daily_close.shift(1)

    tr1 = daily_high_full - daily_low_full
    tr2 = (daily_high_full - prev_close).abs()
    tr3 = (daily_low_full - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # medias sobre sesiones YA CERRADAS, excluyendo la sesion actual (shift causal)
    avg_range_daily = daily_range.shift(1).rolling(n_sesiones, min_periods=n_sesiones).mean()
    atr_daily = true_range.shift(1).rolling(_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()

    avg_range_past = pd.Series(np.nan, index=df.index)
    avg_range_past.loc[close_rows] = avg_range_daily.values
    avg_range_past = avg_range_past.ffill()

    atr_session = pd.Series(np.nan, index=df.index)
    atr_session.loc[close_rows] = atr_daily.values
    atr_session = atr_session.ffill()

    last_session_close = df["close"].where(is_close_bar).ffill()
    stop_level = last_session_close - stop_atr * atr_session

    out = pd.DataFrame(index=df.index)
    out["session_return_running"] = session_return_running
    out["session_range_running"] = session_range_running
    out["avg_range_past"] = avg_range_past
    out["atr_session"] = atr_session
    out["last_session_close"] = last_session_close
    out["stop_level"] = stop_level
    return out


def generate_signals(df, ret_max, rango_mult, n_sesiones, stop_atr):
    sf = _session_frame(df)
    is_close_bar = sf["is_close_bar"]
    is_open_bar = sf["is_open_bar"]
    is_daytime = sf["is_daytime"]
    session_return_running = sf["session_return_running"]
    session_range_running = sf["session_range_running"]

    ind = indicators(df, ret_max, rango_mult, n_sesiones, stop_atr)
    avg_range_past = ind["avg_range_past"]
    stop_level = ind["stop_level"]

    retroceso_contenido = (session_return_running <= 0.0) & (session_return_running >= -ret_max)
    rango_contenido = session_range_running < (rango_mult * avg_range_past)

    entries = is_close_bar & retroceso_contenido & rango_contenido & avg_range_past.notna()
    entries = entries.fillna(False)

    overnight_mask = ~is_daytime
    stop_hit = (df["low"] < stop_level) & overnight_mask & stop_level.notna()

    exits = is_open_bar | stop_hit
    exits = exits.fillna(False)

    return entries, exits