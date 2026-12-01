import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "session_start_hour": (7, 10, "int"),
    "session_end_hour": (16, 19, "int"),
    "ma_period": (5, 30, "int"),
}


def _session_info(df, session_start_hour, session_end_hour):
    hours = df.index.hour
    in_session = (hours >= session_start_hour) & (hours < session_end_hour)
    dates = df.index.normalize()
    return in_session, dates


def indicators(df, session_start_hour, session_end_hour, ma_period):
    in_session, dates = _session_info(df, session_start_hour, session_end_hour)

    tmp = pd.DataFrame({"date": dates, "close": df["close"].values}, index=df.index)
    tmp = tmp[in_session]

    # último cierre observado dentro de la sesión de contado de cada día
    # (solo se conoce una vez terminada esa sesión)
    session_close_by_day = tmp.groupby("date")["close"].last()

    # cierre de la sesión anterior YA finalizada: shift(1) sobre la serie diaria
    prev_session_close = session_close_by_day.shift(1)
    # media móvil de N sesiones previas ya cerradas (también desplazada)
    prev_session_ma = prev_session_close.rolling(ma_period, min_periods=ma_period).mean()

    mapped_close = dates.map(prev_session_close)
    mapped_ma = dates.map(prev_session_ma)

    trend_up = (pd.Series(mapped_close, index=df.index) > pd.Series(mapped_ma, index=df.index))

    out = pd.DataFrame(index=df.index)
    out["prev_session_close"] = pd.Series(mapped_close, index=df.index).astype(float)
    out["prev_session_ma"] = pd.Series(mapped_ma, index=df.index).astype(float)
    out["trend_up"] = trend_up.astype(float)
    out["in_session"] = in_session.astype(float)
    return out


def generate_signals(df, session_start_hour, session_end_hour, ma_period):
    ind = indicators(df, session_start_hour, session_end_hour, ma_period)
    in_session, dates = _session_info(df, session_start_hour, session_end_hour)

    n = len(df)
    positions = pd.DataFrame({"date": dates, "pos": np.arange(n)}, index=df.index)
    sess_positions = positions[in_session]

    first_pos = sess_positions.groupby("date")["pos"].min()
    last_pos = sess_positions.groupby("date")["pos"].max()

    is_first_bar = np.zeros(n, dtype=bool)
    is_first_bar[first_pos.values] = True
    is_last_bar = np.zeros(n, dtype=bool)
    is_last_bar[last_pos.values] = True

    trend_up = ind["trend_up"].fillna(0.0).astype(bool).to_numpy()

    entries = pd.Series(is_first_bar & in_session.to_numpy() & trend_up, index=df.index)
    exits = pd.Series(is_last_bar & in_session.to_numpy(), index=df.index)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits