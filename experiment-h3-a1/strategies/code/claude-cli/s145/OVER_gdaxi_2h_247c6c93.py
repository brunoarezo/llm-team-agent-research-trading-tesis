import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ret_thr": (0.3, 2.5, "float"),
    "vol_n": (10, 60, "int"),
    "trend_ma": (20, 150, "int"),
    "hold_bars": (2, 6, "int"),
    "session_bars": (3, 6, "int"),
}


def _session_return(df, session_bars):
    """
    Retorno de la sesión europea del día, calculado sobre barras ya cerradas.
    session_bars = número de barras de 2h que componen la sesión europea
    (p.ej. 4-5 barras de 2h cubren aprox. de 08:00 a 17:00 CET).
    El retorno se asigna a la ÚLTIMA barra de cada sesión (la que la cierra),
    usando exclusivamente el open de la primera barra y el close de la última
    barra de ese mismo bloque, ambas ya conocidas en ese instante.
    """
    n = len(df)
    session_id = np.arange(n) // session_bars
    open_vals = df["open"].values
    close_vals = df["close"].values

    first_open = pd.Series(open_vals, index=df.index).groupby(session_id).transform("first")
    # el retorno de sesión solo puede conocerse en la última barra del bloque;
    # para barras intermedias no se usa (se calculará el flag solo al cierre)
    r_session = (close_vals - first_open.values) / first_open.values

    is_last_of_session = np.zeros(n, dtype=bool)
    # última barra de cada bloque completo (no el bloque final si está incompleto)
    for sid in np.unique(session_id):
        idx = np.where(session_id == sid)[0]
        if len(idx) == session_bars:
            is_last_of_session[idx[-1]] = True

    r_session_series = pd.Series(r_session, index=df.index)
    is_last_series = pd.Series(is_last_of_session, index=df.index)
    return r_session_series, is_last_series


def indicators(df, ret_thr, vol_n, trend_ma, hold_bars, session_bars):
    r_session, is_last = _session_return(df, session_bars)

    # Solo hay un valor válido de retorno de sesión en la barra de cierre;
    # para el resto de barras se propaga el último valor cerrado conocido
    # (equivalente a "última sesión europea ya materializada").
    r_eu_at_close = r_session.where(is_last)
    r_eu_closed = r_eu_at_close.ffill().shift(1)  # solo sesiones ya completadas y pasadas

    vol_r_eu = r_eu_at_close.ffill().rolling(vol_n, min_periods=vol_n).std().shift(1)

    sma_trend = df["close"].rolling(trend_ma, min_periods=trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["r_eu_closed"] = r_eu_closed
    out["vol_r_eu"] = vol_r_eu
    out["sma_trend"] = sma_trend
    out["is_session_close"] = is_last
    out["z_r_eu"] = r_eu_closed / vol_r_eu.replace(0, np.nan)
    return out


def generate_signals(df, ret_thr, vol_n, trend_ma, hold_bars, session_bars):
    ind = indicators(df, ret_thr, vol_n, trend_ma, hold_bars, session_bars)

    weak_session = ind["z_r_eu"] < -ret_thr
    uptrend = df["close"] > ind["sma_trend"]

    entries = weak_session & uptrend & ind["is_session_close"]
    entries = entries.fillna(False)

    # salida: hold_bars barras de 2h después de la entrada (cuenta fija, sin hora libre)
    entry_idx = np.where(entries.values)[0]
    exits = pd.Series(False, index=df.index)
    n = len(df)
    for i in entry_idx:
        j = i + hold_bars
        if j < n:
            exits.iloc[j] = True

    return entries, exits