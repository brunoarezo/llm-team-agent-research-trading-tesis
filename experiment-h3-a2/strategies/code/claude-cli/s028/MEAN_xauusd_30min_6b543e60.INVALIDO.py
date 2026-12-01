import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (48, 168, "int"),
    "m_dist": (0.6, 2.2, "float"),
    "vol_lookback": (20, 120, "int"),
    "vol_pct": (0.3, 0.7, "float"),
    "stop_mult": (1.2, 3.5, "float"),
}


def _session_anchors(idx):
    hours = idx.hour
    minutes = idx.minute
    return hours, minutes


def indicators(df, atr_period, m_dist, vol_lookback, vol_pct, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    hours = df.index.hour
    minutes = df.index.minute

    # C0: cierre de la barra de las 21:00 GMT, propagado hacia adelante
    # sin usar informacion futura (ffill solo mira hacia atras).
    is_ref_bar = (hours == 21) & (minutes == 0)
    c0_raw = close.where(is_ref_bar)
    c0 = c0_raw.ffill()
    # invalidar C0 que provenga de una sesion demasiado antigua (>24h)
    bars_per_day = int(round(24 * 60 / 30))
    c0_age = pd.Series(np.arange(len(df)), index=df.index)
    last_ref_idx = pd.Series(np.where(is_ref_bar, np.arange(len(df)), np.nan), index=df.index).ffill()
    age_bars = c0_age - last_ref_idx
    c0 = c0.where(age_bars <= bars_per_day)

    # ventana de entrada valida: 22:00 - 01:00 GMT (incluye cruce de medianoche)
    in_entry_window = ((hours >= 22) | (hours < 1)) | ((hours == 1) & (minutes == 0))
    in_entry_window = in_entry_window & (hours != 21)

    dist_threshold = c0 - m_dist * atr

    # volumen acumulado de la ventana asiatica delgada (22:00-01:00) por sesion,
    # usando solo datos ya observados dentro de esa ventana.
    window_id = pd.Series(np.nan, index=df.index)
    window_start = (hours == 22) & (minutes == 0)
    window_counter = window_start.cumsum()
    window_counter = window_counter.where(in_entry_window)
    cum_vol_in_window = volume.where(in_entry_window, 0.0).groupby(window_counter).cumsum()
    cum_vol_in_window = cum_vol_in_window.where(in_entry_window)

    # mediana historica (60 sesiones) del volumen TOTAL acumulado de cada
    # ventana pasada, conocida solo tras haberse completado (bar 01:00).
    session_total_vol = cum_vol_in_window.where((hours == 1) & (minutes == 0))
    session_total_vol_known = session_total_vol.ffill()
    # excluir la sesion en curso: usar el valor conocido de sesiones previas ya cerradas
    completed_sessions = session_total_vol.dropna()
    median_vol_60 = completed_sessions.rolling(60, min_periods=10).median()
    median_vol_60_aligned = median_vol_60.reindex(df.index, method="ffill")

    ind = pd.DataFrame({
        "atr": atr,
        "c0": c0,
        "dist_threshold": dist_threshold,
        "cum_vol_in_window": cum_vol_in_window,
        "median_vol_60": median_vol_60_aligned,
        "in_entry_window": in_entry_window.astype(float),
    }, index=df.index)

    return ind


def generate_signals(df, atr_period, m_dist, vol_lookback, vol_pct, stop_mult):
    ind = indicators(df, atr_period, m_dist, vol_lookback, vol_pct, stop_mult)
    close = df["close"]
    hours = df.index.hour
    minutes = df.index.minute

    atr = ind["atr"]
    c0 = ind["c0"]
    dist_threshold = ind["dist_threshold"]
    cum_vol = ind["cum_vol_in_window"]
    median_vol = ind["median_vol_60"]
    in_window = ind["in_entry_window"].astype(bool)

    vol_ok = cum_vol < (median_vol * (0.5 + (vol_pct - 0.5) * 0 + vol_pct * 0)) if False else (cum_vol < median_vol * (vol_pct / 0.5))
    # nota: vol_pct actua como fraccion relativa a la mediana; simplificar directamente:
    vol_ok = cum_vol < (median_vol * vol_pct * 2.0)

    raw_entry_cond = (
        in_window
        & (close < dist_threshold)
        & close.notna()
        & c0.notna()
        & atr.notna()
        & median_vol.notna()
        & vol_ok
    )

    # solo la PRIMERA barra de la ventana que cumple la condicion dispara entrada;
    # se resetea el "ya disparado" cuando comienza una nueva ventana (22:00).
    window_start = (hours == 22) & (minutes == 0)
    window_group = window_start.cumsum()

    already_fired = pd.Series(False, index=df.index)
    fired_state = False
    prev_group = None
    entries_list = []
    groups = window_group.values
    cond_vals = raw_entry_cond.values
    in_window_vals = in_window.values

    fired_flags = np.zeros(len(df), dtype=bool)
    current_group = None
    group_fired = False
    for i in range(len(df)):
        g = groups[i]
        if g != current_group:
            current_group = g
            group_fired = False
        if in_window_vals[i] and cond_vals[i] and not group_fired:
            fired_flags[i] = True
            group_fired = True

    entries = pd.Series(fired_flags, index=df.index)

    # Salida: recuperacion de C0, o cierre de la barra de las 07:00 GMT
    recovered_c0 = close >= c0
    is_london_open_bar = (hours == 7) & (minutes == 0)

    exits = (recovered_c0 & c0.notna()) | is_london_open_bar

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits