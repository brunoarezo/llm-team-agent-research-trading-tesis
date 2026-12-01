import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "or_bars": (2, 8, "int"),        # barras de 15min que forman el rango de apertura
    "vol_mult": (0.8, 3.0, "float"), # múltiplo de la media de volumen exigido en la ruptura
    "vol_window": (10, 100, "int"),  # ventana para la media móvil de volumen
    "hold_bars": (4, 30, "int"),     # barras máximas de permanencia tras la entrada
}


def _session_time_bounds():
    session_start_t = pd.Timestamp("2000-01-01 09:30").time()
    session_end_t = pd.Timestamp("2000-01-01 16:00").time()
    last_bar_t = (pd.Timestamp("2000-01-01 16:00") - pd.Timedelta(minutes=15)).time()
    return session_start_t, session_end_t, last_bar_t


def _core(df, or_bars, vol_mult, vol_window):
    session_start_t, session_end_t, last_bar_t = _session_time_bounds()

    idx_time = df.index.time
    date_key = df.index.normalize()

    rth_mask = (idx_time >= session_start_t) & (idx_time < session_end_t)

    # Numero de barra dentro de la sesion (0-indexado), solo usa pasado/presente
    bar_in_session = pd.Series(-1, index=df.index, dtype=int)
    if rth_mask.any():
        tmp = pd.DataFrame({"date_key": date_key}, index=df.index)
        bar_in_session.loc[rth_mask] = tmp.loc[rth_mask].groupby("date_key").cumcount()

    # Rango de apertura: usa solo las primeras or_bars barras (ya cerradas) de cada sesion
    form_mask = rth_mask & (bar_in_session >= 0) & (bar_in_session < or_bars)

    work = pd.DataFrame(index=df.index)
    work["date_key"] = date_key
    work["high"] = df["high"]
    work["low"] = df["low"]

    or_high_by_date = work.loc[form_mask].groupby("date_key")["high"].max()
    or_low_by_date = work.loc[form_mask].groupby("date_key")["low"].min()

    or_high_raw = work["date_key"].map(or_high_by_date)
    or_low_raw = work["date_key"].map(or_low_by_date)

    # El nivel solo es utilizable una vez la formacion del rango ha cerrado
    valid_or = bar_in_session >= or_bars
    or_high = or_high_raw.where(valid_or)
    or_low = or_low_raw.where(valid_or)

    # Media de volumen (solo pasado y presente, sin estadisticos de toda la serie)
    vol_avg = df["volume"].rolling(vol_window, min_periods=vol_window).mean()
    volume_ratio = df["volume"] / vol_avg

    return {
        "date_key": date_key,
        "bar_in_session": bar_in_session,
        "valid_or": valid_or,
        "or_high": or_high,
        "or_low": or_low,
        "vol_avg": vol_avg,
        "volume_ratio": volume_ratio,
        "last_bar_t": last_bar_t,
    }


def indicators(df, or_bars, vol_mult, vol_window, hold_bars):
    c = _core(df, or_bars, vol_mult, vol_window)

    out = pd.DataFrame(index=df.index)
    out["bar_in_session"] = c["bar_in_session"]
    out["or_high"] = c["or_high"]
    out["or_low"] = c["or_low"]
    out["vol_avg"] = c["vol_avg"]
    out["volume_ratio"] = c["volume_ratio"]
    out["vol_mult_threshold"] = vol_mult
    out["dist_to_or_high"] = df["close"] - c["or_high"]
    out["dist_to_or_low"] = df["close"] - c["or_low"]
    return out


def generate_signals(df, or_bars, vol_mult, vol_window, hold_bars):
    c = _core(df, or_bars, vol_mult, vol_window)

    bar_in_session = c["bar_in_session"]
    or_high = c["or_high"]
    or_low = c["or_low"]
    vol_avg = c["vol_avg"]
    date_key = c["date_key"]
    last_bar_t = c["last_bar_t"]

    breakout_cond = (
        (bar_in_session >= or_bars)
        & (df["close"] > or_high)
        & (df["volume"] > vol_mult * vol_avg)
    )
    breakout_cond = breakout_cond.fillna(False)

    # Una sola entrada por sesion: solo la primera barra donde se cumple la condicion
    cum_true = breakout_cond.groupby(date_key).cumsum()
    entries = breakout_cond & (cum_true == 1)

    # Numero de barra en el que se produjo la entrada, propagado hacia adelante en la sesion
    entry_bar_marker = bar_in_session.where(entries).astype(float)
    entry_bar_marker = entry_bar_marker.groupby(date_key).ffill()

    bars_since_entry = bar_in_session - entry_bar_marker
    exit_hold = entry_bar_marker.notna() & (bars_since_entry >= hold_bars)

    # Stop logico: el cierre perfora el minimo del rango de apertura
    exit_stop = (df["close"] < or_low).fillna(False)

    # Cierre de sesion: ultima barra de la sesion americana
    exit_eod = pd.Series(df.index.time == last_bar_t, index=df.index)

    exits = exit_eod | exit_stop | exit_hold

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits