import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "R": (1, 6, "int"),
    "bias_buffer_frac": (0.0, 0.6, "float"),
    "pullback_confirm_frac": (0.0, 0.5, "float"),
    "max_entry_bars": (2, 12, "int"),
    "stop_buffer_frac": (0.0, 0.3, "float"),
}

# Horario fijo de la subasta de cierre en efectivo de Xetra/Fráncfort (conocido
# de antemano, no derivado de los datos). Se usa solo para la salida forzada
# por tiempo; a diferencia de contar cuántas barras trae cada día (lo que
# exigiría conocer por adelantado el tamaño completo de la sesión), comparar
# la hora de la propia barra contra una constante fija no mira al futuro.
_SESSION_END_MINUTES = 17 * 60 + 30


def _session_scaffold(df, R):
    date = df.index.normalize()
    session_bar_idx = df.groupby(date).cumcount()

    is_or_window = session_bar_idx < R

    or_high = (
        df["high"].where(is_or_window).groupby(date).cummax().groupby(date).ffill()
    )
    or_low = (
        df["low"].where(is_or_window).groupby(date).cummin().groupby(date).ffill()
    )
    day_open = df["open"].where(session_bar_idx == 0).groupby(date).ffill()
    close_at_R = df["close"].where(session_bar_idx == (R - 1)).groupby(date).ffill()

    return date, session_bar_idx, or_high, or_low, day_open, close_at_R


def indicators(df, R, bias_buffer_frac, pullback_confirm_frac, max_entry_bars, stop_buffer_frac):
    date, session_bar_idx, or_high, or_low, day_open, close_at_R = _session_scaffold(df, R)

    or_range = (or_high - or_low).clip(lower=1e-9)
    or_mid = (or_high + or_low) / 2.0

    bias_up = (close_at_R > day_open) & (close_at_R >= (or_high - bias_buffer_frac * or_range))
    bias_up = bias_up.fillna(False)

    after_or = session_bar_idx >= R
    within_entry_window = session_bar_idx < (R + max_entry_bars)

    touched_mid_now = after_or & (df["low"] <= or_mid)
    touched_mid_ever = touched_mid_now.groupby(date).cummax().fillna(False)

    minutes_of_day = (df.index.hour * 60 + df.index.minute).astype(float)
    session_end_flag = minutes_of_day >= _SESSION_END_MINUTES

    stop_level = or_low - stop_buffer_frac * or_range

    out = pd.DataFrame(index=df.index)
    out["session_bar_idx"] = session_bar_idx.astype(float)
    out["or_high"] = or_high
    out["or_low"] = or_low
    out["or_mid"] = or_mid
    out["or_range"] = or_range
    out["day_open"] = day_open
    out["close_at_R"] = close_at_R
    out["bias_up"] = bias_up.astype(float)
    out["touched_mid_ever"] = touched_mid_ever.astype(float)
    out["stop_level"] = stop_level
    out["minutes_of_day"] = minutes_of_day
    out["session_end_flag"] = session_end_flag.astype(float)
    out["within_entry_window"] = (after_or & within_entry_window).astype(float)
    return out


def generate_signals(df, R, bias_buffer_frac, pullback_confirm_frac, max_entry_bars, stop_buffer_frac):
    date, session_bar_idx, or_high, or_low, day_open, close_at_R = _session_scaffold(df, R)

    or_range = (or_high - or_low).clip(lower=1e-9)
    or_mid = (or_high + or_low) / 2.0

    bias_up = (close_at_R > day_open) & (close_at_R >= (or_high - bias_buffer_frac * or_range))
    bias_up = bias_up.fillna(False)

    after_or = session_bar_idx >= R
    within_entry_window = session_bar_idx < (R + max_entry_bars)

    touched_mid_now = after_or & (df["low"] <= or_mid)
    touched_mid_ever = touched_mid_now.groupby(date).cummax().fillna(False)

    reclaim_confirmed = df["close"] > (or_mid + pullback_confirm_frac * or_range)

    raw_entry = (
        bias_up
        & after_or
        & within_entry_window
        & touched_mid_ever
        & reclaim_confirmed
    ).fillna(False)

    # una sola entrada por sesión: nos quedamos solo con la primera barra True del día
    entries = raw_entry & (raw_entry.groupby(date).cumsum() == 1)

    minutes_of_day = df.index.hour * 60 + df.index.minute
    session_end_flag = minutes_of_day >= _SESSION_END_MINUTES

    stop_level = or_low - stop_buffer_frac * or_range
    stop_hit = after_or & (df["close"] < stop_level)

    exits = (session_end_flag | stop_hit).fillna(False)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits