import pandas as pd
import numpy as np

PARAM_SPACE = {
    "buffer_bp": (0, 30, "int"),
    "entry_end_hour": (8, 15, "int"),
    "exit_hour": (13, 22, "int"),
    "range_pctile": (30, 100, "float"),
}


def _night_session_components(df):
    """Construye, sin usar información futura, el rango nocturno asociado
    a cada barra de la sesión diurna del DAX contado europeo.

    - Barras 'nocturnas': hora >= 18 o hora < 9 (fuera del horario de contado
      europeo, formadas con libro fino del CFD).
    - Barras 'diurnas': 9 <= hora < 18 (horario del contado europeo).
    Cada barra nocturna con hora >= 18 pertenece a la sesión del día SIGUIENTE
    (alimenta la apertura de mañana); las de madrugada (hora < 9) pertenecen
    a la sesión del mismo día calendario.
    El rango nocturno de una sesión solo usa barras que ya cerraron antes de
    que empiece esa sesión diurna, por lo que no hay fuga de información
    hacia las barras diurnas que lo consumen.
    """
    idx = df.index
    hours = idx.hour

    is_night = (hours >= 18) | (hours < 9)
    is_day = (hours >= 9) & (hours < 18)

    day_ts = pd.Series(idx.normalize(), index=idx)
    session_date = day_ts.copy()
    night_late_mask = hours >= 18
    session_date[night_late_mask] = day_ts[night_late_mask] + pd.Timedelta(days=1)

    night_high_by_session = df.loc[is_night].groupby(session_date[is_night])["high"].max()
    night_low_by_session = df.loc[is_night].groupby(session_date[is_night])["low"].min()
    night_high_by_session = night_high_by_session.sort_index()
    night_low_by_session = night_low_by_session.sort_index()

    range_pct_by_session = (night_high_by_session - night_low_by_session) / night_low_by_session

    night_high = session_date.map(night_high_by_session)
    night_low = session_date.map(night_low_by_session)
    range_pct = session_date.map(range_pct_by_session)

    # Solo tiene sentido usar/mostrar el rango nocturno en las barras diurnas
    # que le siguen cronológicamente; en las barras nocturnas se oculta para
    # no insinuar información aún no cerrada de la propia noche.
    night_high = night_high.where(is_day)
    night_low = night_low.where(is_day)
    range_pct = range_pct.where(is_day)

    return is_day, hours, night_high, night_low, range_pct, range_pct_by_session, session_date


def indicators(df, buffer_bp, entry_end_hour, exit_hour, range_pctile):
    (is_day, hours, night_high, night_low, range_pct,
     range_pct_by_session, session_date) = _night_session_components(df)

    rolling_threshold_by_session = range_pct_by_session.rolling(
        100, min_periods=20
    ).quantile(range_pctile / 100.0)
    threshold = session_date.map(rolling_threshold_by_session).where(is_day)

    nivel = night_high * (1.0 + buffer_bp / 10000.0)

    out = pd.DataFrame(index=df.index)
    out["night_high"] = night_high
    out["night_low"] = night_low
    out["range_pct"] = range_pct
    out["range_threshold"] = threshold
    out["nivel_entrada"] = nivel
    out["hour"] = hours
    out["is_day_session"] = is_day
    return out


def generate_signals(df, buffer_bp, entry_end_hour, exit_hour, range_pctile):
    ind = indicators(df, buffer_bp, entry_end_hour, exit_hour, range_pctile)

    is_day = ind["is_day_session"]
    hours = ind["hour"]
    night_high = ind["night_high"]
    nivel = ind["nivel_entrada"]
    range_pct = ind["range_pct"]
    threshold = ind["range_threshold"]

    quality_ok = (range_pct <= threshold).fillna(False)

    breakout_cond = (df["open"] > nivel) | (df["close"] > nivel)

    entries = (
        is_day
        & (hours < entry_end_hour)
        & breakout_cond.fillna(False)
        & quality_ok
    ).fillna(False)

    exit_time_cond = is_day & (hours >= exit_hour)
    exit_fail_cond = is_day & (df["close"] < night_high)

    exits = (exit_time_cond | exit_fail_cond.fillna(False)).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits