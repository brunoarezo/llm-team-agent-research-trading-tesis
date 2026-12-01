import pandas as pd
import numpy as np

PARAM_SPACE = {
    "us_open_hour": (11, 16, "int"),
    "us_close_hour": (19, 23, "int"),
    "pos_cierre": (0.1, 0.5, "float"),
    "ret_min_pct": (0.0, 1.5, "float"),
    "hold_bars": (4, 16, "int"),
}


def _session_frame(df, us_open_hour, us_close_hour):
    hours = df.index.hour
    session_mask = (hours >= us_open_hour) & (hours <= us_close_hour)
    session_id = df.index.normalize().where(session_mask, other=pd.NaT)
    return session_mask, session_id


def indicators(df, us_open_hour, us_close_hour, pos_cierre, ret_min_pct, hold_bars):
    session_mask, session_id = _session_frame(df, us_open_hour, us_close_hour)
    grp = pd.Series(session_id, index=df.index)

    session_open = df["open"].groupby(grp).transform("first")
    session_high = df["high"].groupby(grp).cummax()
    session_low = df["low"].groupby(grp).cummin()

    session_open = session_open.where(session_mask)
    session_high = session_high.where(session_mask)
    session_low = session_low.where(session_mask)

    retorno_sesion_pct = (df["close"] - session_open) / session_open * 100.0

    rango = session_high - session_low
    pos_en_rango = (df["close"] - session_low) / rango.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["session_open"] = session_open
    out["session_high"] = session_high
    out["session_low"] = session_low
    out["retorno_sesion_pct"] = retorno_sesion_pct
    out["pos_en_rango"] = pos_en_rango
    out["es_cierre_sesion"] = (df.index.hour == us_close_hour) & session_mask
    return out


def generate_signals(df, us_open_hour, us_close_hour, pos_cierre, ret_min_pct, hold_bars):
    ind = indicators(df, us_open_hour, us_close_hour, pos_cierre, ret_min_pct, hold_bars)

    es_cierre = ind["es_cierre_sesion"].fillna(False).astype(bool)
    venta_sostenida = ind["retorno_sesion_pct"] <= -ret_min_pct
    cierre_bajo_rango = ind["pos_en_rango"] < pos_cierre

    entries = (es_cierre & venta_sostenida & cierre_bajo_rango).fillna(False).astype(bool)
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits