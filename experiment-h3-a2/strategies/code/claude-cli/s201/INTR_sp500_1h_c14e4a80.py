import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hours_before": (1, 5, "int"),
    "min_ret": (0.0, 1.5, "float"),
    "ret_cap": (0.5, 5.0, "float"),
    "hold_bars": (1, 6, "int"),
}

_CLOSE_HOUR = 22         # cierre de contado US (en la zona horaria del índice, CET)
_SESSION_OPEN_HOUR = 15  # primera barra horaria de la sesión de contado US


def _session_cum_return_pct(df):
    """Retorno acumulado (%) desde la apertura de la sesión US hasta cada
    barra. Usa únicamente el close de la barra de apertura de esa misma
    sesión, un dato ya materializado en cuanto esa barra cierra, y por tanto
    disponible sin mirar al futuro en ninguna barra posterior."""
    session = df.index.normalize()
    hour = df.index.hour
    open_bar_close = df["close"].where(hour == _SESSION_OPEN_HOUR)
    session_open_close = open_bar_close.groupby(session).transform("first")
    cum_ret = (df["close"] / session_open_close - 1.0) * 100.0
    cum_ret = cum_ret.where(hour >= _SESSION_OPEN_HOUR)
    return cum_ret


def indicators(df, hours_before, min_ret, ret_cap, hold_bars):
    hour = df.index.hour
    entry_hour = _CLOSE_HOUR - hours_before

    cum_ret = _session_cum_return_pct(df)

    out = pd.DataFrame(index=df.index)
    out["cum_ret_pct"] = cum_ret
    out["is_tue_thu"] = df.index.dayofweek.isin([1, 3]).astype(float)
    out["is_entry_hour"] = (hour == entry_hour).astype(float)
    out["is_close_hour"] = (hour == _CLOSE_HOUR).astype(float)
    out["hours_to_close"] = (_CLOSE_HOUR - hour).astype(float)
    return out


def generate_signals(df, hours_before, min_ret, ret_cap, hold_bars):
    ind = indicators(df, hours_before, min_ret, ret_cap, hold_bars)

    hour = df.index.hour
    entry_hour = _CLOSE_HOUR - hours_before

    day_ok = pd.Series(df.index.dayofweek.isin([1, 3]), index=df.index)
    is_entry_hour = pd.Series(hour == entry_hour, index=df.index)
    is_close_hour = pd.Series(hour == _CLOSE_HOUR, index=df.index)

    cum_ret = ind["cum_ret_pct"]
    ret_ok = (cum_ret > min_ret) & (cum_ret < ret_cap)

    entries = day_ok & is_entry_hour & ret_ok
    entries = entries.fillna(False).astype(bool)

    # Salida: cierre de la última barra de la sesión US del día, o tras
    # `hold_bars` barras desde la entrada, lo que llegue antes.
    session = df.index.normalize()
    pos = pd.Series(np.arange(len(df)), index=df.index)

    entry_pos = pos.where(entries.to_numpy())
    entry_pos_ffill = entry_pos.groupby(session).ffill()

    bars_since_entry = pos - entry_pos_ffill
    hold_exit = entry_pos_ffill.notna() & (bars_since_entry >= hold_bars)

    exits = is_close_hour | hold_exit
    exits = exits.fillna(False).astype(bool)

    return entries, exits