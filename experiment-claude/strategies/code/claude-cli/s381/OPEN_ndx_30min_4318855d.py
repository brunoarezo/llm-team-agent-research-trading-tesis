import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_body": (0.5, 3.0, "float"),
    "q_vol": (0.5, 3.0, "float"),
    "lookback_sessions": (10, 40, "int"),
    "hold_max": (2, 20, "int"),
}


def _session_id(df):
    # Un id entero que cambia cada vez que cambia el dia calendario de la barra.
    dates = pd.Series(df.index.date, index=df.index)
    return (dates != dates.shift(1)).cumsum()


def _session_stats(df, sess_id, lookback_sessions):
    # Estadisticos por sesion calculados SOLO con la primera barra de cada sesion.
    first = df.groupby(sess_id).agg(
        open_first=("open", "first"),
        close_first=("close", "first"),
        low_first=("low", "first"),
        vol_first=("volume", "first"),
    )
    first["signed_body"] = first["close_first"] - first["open_first"]
    first["abs_body"] = first["signed_body"].abs()

    # Mediana de las ULTIMAS `lookback_sessions` sesiones anteriores (shift(1)
    # excluye la sesion actual, evitando cualquier fuga de datos futuros).
    first["med_body"] = (
        first["abs_body"].shift(1).rolling(lookback_sessions, min_periods=5).median()
    )
    first["med_vol"] = (
        first["vol_first"].shift(1).rolling(lookback_sessions, min_periods=5).median()
    )
    return first


def indicators(df, k_body, q_vol, lookback_sessions, hold_max):
    sess_id = _session_id(df)
    stats = _session_stats(df, sess_id, lookback_sessions)

    signed_body_map = sess_id.map(stats["signed_body"])
    abs_body_map = sess_id.map(stats["abs_body"])
    vol_first_map = sess_id.map(stats["vol_first"])
    low_first_map = sess_id.map(stats["low_first"])
    med_body_map = sess_id.map(stats["med_body"])
    med_vol_map = sess_id.map(stats["med_vol"])

    bar_pos = df.groupby(sess_id).cumcount()

    out = pd.DataFrame(index=df.index)
    out["bar_pos"] = bar_pos
    out["first_bar_signed_body"] = signed_body_map
    out["first_bar_abs_body"] = abs_body_map
    out["first_bar_volume"] = vol_first_map
    out["first_bar_low"] = low_first_map
    out["median_body_ref"] = med_body_map
    out["median_vol_ref"] = med_vol_map
    out["body_ratio"] = abs_body_map / med_body_map
    out["vol_ratio"] = vol_first_map / med_vol_map
    out["body_threshold"] = k_body * med_body_map
    out["vol_threshold"] = q_vol * med_vol_map
    return out


def generate_signals(df, k_body, q_vol, lookback_sessions, hold_max):
    sess_id = _session_id(df)
    ind = indicators(df, k_body, q_vol, lookback_sessions, hold_max)

    bar_pos = ind["bar_pos"]
    n_bars = df.groupby(sess_id).transform("size")
    is_second_bar = bar_pos == 1
    is_last_bar = bar_pos == (n_bars - 1)

    # Condicion de desequilibrio evaluada SOLO sobre la primera barra ya
    # cerrada de la sesion (valores propagados de forma constante a lo largo
    # de la sesion, disponibles desde que esa barra cerro).
    bullish = ind["first_bar_signed_body"] > 0
    body_cond = ind["first_bar_abs_body"] > ind["body_threshold"]
    vol_cond = ind["first_bar_volume"] > ind["vol_threshold"]
    signal_ok = bullish & body_cond & vol_cond & ind["median_body_ref"].notna() & ind["median_vol_ref"].notna()

    # Entrada en la apertura de la SEGUNDA barra de la sesion.
    entries = (signal_ok & is_second_bar).fillna(False)

    bars_held = bar_pos - 1  # 0 en la propia barra de entrada (bar_pos == 1)
    invalidation = (df["close"] < ind["first_bar_low"]) & (bar_pos >= 1)
    hold_timeout = (bars_held >= hold_max) & (bar_pos >= 1)
    session_end = is_last_bar & (bar_pos >= 1)

    exits = (invalidation | hold_timeout | session_end).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits