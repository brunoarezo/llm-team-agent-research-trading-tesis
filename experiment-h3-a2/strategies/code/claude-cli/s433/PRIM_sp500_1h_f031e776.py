import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# SP500 1h: recompra forzada del gestor de volatilidad objetivo,
# cobrada solo dentro de la sesion de caja
# ---------------------------------------------------------------------------
# Parametros libres (max 5):
#   rv_window      -> ventana de la varianza realizada (en barras de 1h)
#   rv_q           -> cuantil que define "estado tranquilo"
#   rv_hist        -> ventana historica para el cuantil/mediana de rv
#   shock_lookback -> ventanas previas en las que debio haber un shock de rv
#   max_hold       -> maximo de barras en posicion
#
# Constantes fijas de sesion (no son parametros libres porque no escalan
# ni discriminan el tamano de la operacion, son una regla de calendario
# de mercado, igual que "no sostener de un dia a otro"):
SESSION_OPEN_HOUR = 9     # primera hora (bar) de la sesion de caja
SESSION_CLOSE_HOUR = 16   # hora de cierre de caja (la barra 15->16 es la ultima)
SESSION_BARS_WINDOW = 5   # nucleo de apertura: primeras N barras de la sesion

PARAM_SPACE = {
    "rv_window": (6, 30, "int"),
    "rv_q": (0.10, 0.45, "float"),
    "rv_hist": (150, 1000, "int"),
    "shock_lookback": (8, 80, "int"),
    "max_hold": (2, 9, "int"),
}


def _session_info(index):
    """Devuelve (session_mask, bars_from_open, last_session_bar_mask)."""
    hour = index.hour
    session_mask = (hour >= SESSION_OPEN_HOUR) & (hour < SESSION_CLOSE_HOUR)
    last_session_bar_mask = hour == (SESSION_CLOSE_HOUR - 1)

    day = index.normalize()
    day_s = pd.Series(day, index=index)
    sess_s = pd.Series(session_mask, index=index)

    # Conteo de barra dentro de la sesion (1 = primera barra de apertura)
    bars_from_open = np.zeros(len(index), dtype=float)
    counters = {}
    day_vals = day_s.values
    sess_vals = sess_s.values
    for i in range(len(index)):
        d = day_vals[i]
        if sess_vals[i]:
            counters[d] = counters.get(d, 0) + 1
            bars_from_open[i] = counters[d]
        else:
            bars_from_open[i] = np.nan

    return (
        pd.Series(session_mask, index=index),
        pd.Series(bars_from_open, index=index),
        pd.Series(last_session_bar_mask, index=index),
    )


def indicators(df, rv_window, rv_q, rv_hist, shock_lookback, max_hold):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    rv = (log_ret ** 2).rolling(rv_window).sum()

    rv_thresh = rv.rolling(rv_hist).quantile(rv_q)
    rv_median = rv.rolling(rv_hist).median()

    calm = rv < rv_thresh
    above_median_prev = (rv > rv_median).shift(1)
    shock_recent = above_median_prev.rolling(shock_lookback).max().fillna(0).astype(bool)

    session_mask, bars_from_open, last_session_bar = _session_info(df.index)
    in_entry_window = session_mask & (bars_from_open <= SESSION_BARS_WINDOW)

    out = pd.DataFrame(index=df.index)
    out["rv"] = rv
    out["rv_thresh"] = rv_thresh
    out["rv_median"] = rv_median
    out["calm"] = calm.astype(float)
    out["shock_recent"] = shock_recent.astype(float)
    out["session_mask"] = session_mask.astype(float)
    out["bars_from_open"] = bars_from_open
    out["last_session_bar"] = last_session_bar.astype(float)
    return out


def generate_signals(df, rv_window, rv_q, rv_hist, shock_lookback, max_hold):
    ind = indicators(df, rv_window, rv_q, rv_hist, shock_lookback, max_hold)

    rv = ind["rv"]
    rv_median = ind["rv_median"]
    calm = ind["calm"].fillna(0).astype(bool)
    calm_prev = calm.shift(1).fillna(False)
    shock_recent = ind["shock_recent"].astype(bool)
    session_mask = ind["session_mask"].astype(bool)
    bars_from_open = ind["bars_from_open"]
    last_session_bar = ind["last_session_bar"].astype(bool)

    cross_in = calm & (~calm_prev)
    in_entry_window = session_mask & (bars_from_open <= SESSION_BARS_WINDOW)

    raw_entry = cross_in & shock_recent & in_entry_window
    raw_entry = raw_entry.fillna(False).to_numpy()

    rv_vals = rv.to_numpy()
    rv_median_vals = rv_median.to_numpy()
    last_bar_vals = last_session_bar.to_numpy()
    session_vals = session_mask.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    hold_count = 0

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                hold_count = 0
            continue

        hold_count += 1

        rv_is_valid = not np.isnan(rv_vals[i]) and not np.isnan(rv_median_vals[i])
        state_ended = rv_is_valid and (rv_vals[i] > rv_median_vals[i])
        hold_exceeded = hold_count >= max_hold
        session_end = last_bar_vals[i] or (not session_vals[i])

        if state_ended or hold_exceeded or session_end:
            exits[i] = True
            in_position = False
            hold_count = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits