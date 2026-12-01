import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_entry": (0.5, 3.0, "float"),
    "k_exit": (0.2, 3.0, "float"),
    "n_vol": (5, 30, "int"),
    "hold_bars": (10, 100, "int"),
}


def _compute(df, k_entry, k_exit, n_vol, hold_bars):
    """Calcula todas las series intermedias necesarias, sin usar datos futuros."""
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    # --- identificar el primer bar de cada semana ISO usando solo el pasado ---
    iso = df.index.isocalendar()
    week_id = pd.Series(
        iso["year"].astype(int).values * 100 + iso["week"].astype(int).values,
        index=df.index,
    )
    # comparar la semana del bar actual con la del bar ANTERIOR (no futuro)
    is_new_week = (week_id != week_id.shift(1))
    if len(is_new_week) > 0:
        is_new_week.iloc[0] = False
    is_new_week = is_new_week.fillna(False)

    # --- retorno de cada bar (usa solo cierre actual y anterior) ---
    ret = close.pct_change()

    # en el bar t (primer bar de la nueva semana), el bar t-1 fue el cierre
    # forzado de la semana anterior. Ya está cerrado -> no es información futura.
    ret_prev_bar = ret.shift(1)
    vol_prev_bar = volume.shift(1)

    # serie dispersa: solo tiene valor en los bars de "nueva semana", con el
    # retorno/volumen del cierre semanal que acaba de terminar
    weekclose_ret = ret_prev_bar.where(is_new_week)
    weekclose_vol = vol_prev_bar.where(is_new_week)

    events_ret = weekclose_ret.dropna()
    events_vol = weekclose_vol.dropna()

    # sigma y mediana calculadas con las n_vol semanas PREVIAS (shift(1) sobre
    # los propios eventos), excluyendo el cierre que se está evaluando ahora
    sigma_events = events_ret.shift(1).rolling(n_vol, min_periods=n_vol).std()
    median_events = events_vol.shift(1).rolling(n_vol, min_periods=n_vol).median()

    sigma_full = sigma_events.reindex(df.index).ffill()
    vol_median_full = median_events.reindex(df.index).ffill()

    # --- condiciones de entrada, solo evaluables en el primer bar de la semana ---
    cond_ret = ret_prev_bar < (-k_entry * sigma_full)
    cond_vol = vol_prev_bar > vol_median_full
    entries = (is_new_week & cond_ret & cond_vol).fillna(False).astype(bool)

    # --- gestión de la salida ---
    entry_id = entries.cumsum()
    bars_since_entry = df.groupby(entry_id).cumcount()

    entry_price = open_.where(entries).ffill()
    entry_sigma = sigma_full.where(entries).ffill()
    target_price = entry_price * (1.0 + k_exit * entry_sigma)

    exit_timed = bars_since_entry == hold_bars
    exit_profit = (close >= target_price) & (bars_since_entry >= 1)

    has_open_pos = entry_price.notna()
    exits = ((exit_timed | exit_profit) & has_open_pos).fillna(False).astype(bool)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_prev_bar"] = ret_prev_bar
    out["vol_prev_bar"] = vol_prev_bar
    out["is_new_week"] = is_new_week.astype(int)
    out["sigma"] = sigma_full
    out["vol_median"] = vol_median_full
    out["entry_price"] = entry_price
    out["entry_sigma"] = entry_sigma
    out["target_price"] = target_price
    out["bars_since_entry"] = bars_since_entry
    out["entries_raw"] = entries.astype(int)
    out["exits_raw"] = exits.astype(int)
    return out, entries, exits


def indicators(df, k_entry, k_exit, n_vol, hold_bars):
    out, _, _ = _compute(df, k_entry, k_exit, n_vol, hold_bars)
    return out


def generate_signals(df, k_entry, k_exit, n_vol, hold_bars):
    _, entries, exits = _compute(df, k_entry, k_exit, n_vol, hold_bars)
    return entries, exits