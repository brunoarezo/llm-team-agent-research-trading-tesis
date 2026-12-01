import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Sesión de contado (cash) del SP500 tal y como llega en el feed CFD 15min:
# 15:30-22:00 (hora de la marca de inicio de barra). La última barra de la
# sesión es la de 21:45 (cubre 21:45-22:00).
# ---------------------------------------------------------------------------
_RTH_START_H, _RTH_START_M = 15, 30
_RTH_END_H = 22
_LAST_BAR_H, _LAST_BAR_M = 21, 45

PARAM_SPACE = {
    "e_min": (0.15, 0.80, "float"),
    "atr_n": (8, 35, "int"),
    "conf_bars": (3, 12, "int"),
    "hold_bars": (4, 24, "int"),
}


def _core(df, e_min, atr_n, conf_bars, hold_bars):
    idx = df.index
    hour = idx.hour
    minute = idx.minute

    is_rth = ((hour > _RTH_START_H) | ((hour == _RTH_START_H) & (minute >= _RTH_START_M))) & (hour < _RTH_END_H)
    is_rth = pd.Series(is_rth, index=idx)

    day = pd.Series(idx.normalize(), index=idx)
    day_rth = day[is_rth]

    open_rth = df.loc[is_rth, "open"]
    high_rth = df.loc[is_rth, "high"]
    low_rth = df.loc[is_rth, "low"]
    close_rth = df.loc[is_rth, "close"]

    # --- estadísticos diarios de la sesión de contado, causales entre días ---
    daily = pd.DataFrame({
        "day_open": open_rth.groupby(day_rth).first(),
        "day_high": high_rth.groupby(day_rth).max(),
        "day_low": low_rth.groupby(day_rth).min(),
        "day_close": close_rth.groupby(day_rth).last(),
    })
    daily["day_range"] = daily["day_high"] - daily["day_low"]
    daily["atr_d"] = daily["day_range"].shift(1).rolling(atr_n, min_periods=atr_n).mean()
    daily["c_prev"] = daily["day_close"].shift(1)
    daily["ext"] = (daily["day_open"] - daily["c_prev"]) / daily["atr_d"]

    day_series = pd.Series(day, index=idx)
    ext_full = day_series.map(daily["ext"]).where(is_rth)
    atr_full = day_series.map(daily["atr_d"]).where(is_rth)
    c_prev_full = day_series.map(daily["c_prev"]).where(is_rth)

    # --- posición dentro de la sesión (0-indexada), solo barras de contado ---
    n_rth = df.loc[is_rth, "close"].groupby(day_rth).cumcount()
    n_full = pd.Series(np.nan, index=idx)
    n_full.loc[is_rth] = n_rth.values

    # --- máximo/mínimo de todas las barras PREVIAS de la sesión (causal) ---
    high_shift = high_rth.groupby(day_rth).shift(1)
    running_max_prior_rth = high_shift.groupby(day_rth).cummax()
    low_shift = low_rth.groupby(day_rth).shift(1)
    running_min_prior_rth = low_shift.groupby(day_rth).cummin()

    running_max_prior = pd.Series(np.nan, index=idx)
    running_max_prior.loc[is_rth] = running_max_prior_rth.values
    running_min_prior = pd.Series(np.nan, index=idx)
    running_min_prior.loc[is_rth] = running_min_prior_rth.values

    # --- condición de entrada (confirmación de fallo de ruptura bajista) ---
    gate = ext_full <= -e_min
    window = is_rth & (n_full >= 1) & (n_full <= conf_bars)
    confirm = df["close"] > running_max_prior
    raw_entry = (gate & window & confirm).fillna(False)

    entry_rank = raw_entry.astype(int).groupby(day_series).cumsum()
    entries = raw_entry & (entry_rank == 1)

    # --- valores fijados en la barra de entrada, propagados solo hacia adelante ---
    entry_n_marked = n_full.where(entries)
    entry_n_of_day = entry_n_marked.groupby(day_series).ffill()

    entry_low_marked = running_min_prior.where(entries)
    session_low_at_entry = entry_low_marked.groupby(day_series).ffill()

    bars_since_entry = n_full - entry_n_of_day

    is_last_bar = is_rth & (hour == _LAST_BAR_H) & (minute == _LAST_BAR_M)
    is_last_bar = pd.Series(is_last_bar, index=idx)

    exit_target = is_rth & c_prev_full.notna() & (df["close"] >= c_prev_full)
    exit_hold = is_rth & bars_since_entry.notna() & (bars_since_entry >= hold_bars)
    exit_stop = is_rth & session_low_at_entry.notna() & (df["close"] < session_low_at_entry)
    exit_eod = is_last_bar

    exits = (exit_target | exit_hold | exit_stop | exit_eod).fillna(False)

    ind = pd.DataFrame({
        "is_rth": is_rth.astype(float),
        "ext": ext_full,
        "atr_d": atr_full,
        "c_prev": c_prev_full,
        "bar_in_session": n_full,
        "running_max_prior": running_max_prior,
        "running_min_prior": running_min_prior,
        "bars_since_entry": bars_since_entry,
        "session_low_at_entry": session_low_at_entry,
    }, index=idx)

    return ind, entries.astype(bool), exits.astype(bool)


def indicators(df, e_min, atr_n, conf_bars, hold_bars):
    ind, _, _ = _core(df, e_min, atr_n, conf_bars, hold_bars)
    return ind


def generate_signals(df, e_min, atr_n, conf_bars, hold_bars):
    _, entries, exits = _core(df, e_min, atr_n, conf_bars, hold_bars)
    return entries, exits