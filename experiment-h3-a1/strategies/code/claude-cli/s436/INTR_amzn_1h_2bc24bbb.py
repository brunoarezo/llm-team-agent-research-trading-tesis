import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_slots": (1, 5, "int"),
    "vol_mult": (0.5, 2.5, "float"),
    "min_or_range": (0.3, 1.5, "float"),
}


def _session_position(df):
    """Posición de la barra dentro de su sesión (0 = primera barra del día)."""
    day = df.index.normalize() if hasattr(df.index, "normalize") else pd.Series(df.index.date, index=df.index)
    day_key = df.index.date
    day_key = pd.Series(day_key, index=df.index)
    pos = day_key.groupby(day_key).cumcount()
    return pos


def indicators(df, entry_slots, vol_mult, min_or_range):
    day_key = pd.Series(df.index.date, index=df.index)
    pos_in_day = day_key.groupby(day_key).cumcount()

    # OR_high / OR_low: máximo/mínimo de la PRIMERA barra de cada sesión,
    # propagados hacia adelante dentro del mismo día (sin usar barras futuras).
    is_first_bar = pos_in_day == 0
    or_high_raw = df["high"].where(is_first_bar)
    or_low_raw = df["low"].where(is_first_bar)
    or_high = or_high_raw.groupby(day_key).ffill()
    or_low = or_low_raw.groupby(day_key).ffill()

    or_range_rel = (or_high - or_low) / df["close"]

    # Rango relativo de la primera barra de cada día (serie por día, solo
    # con el valor en la barra de apertura; luego se propaga hacia adelante).
    first_bar_range_rel = ((df["high"] - df["low"]) / df["close"]).where(is_first_bar)
    first_bar_range_rel_ffilled = first_bar_range_rel.groupby(day_key).ffill()

    # Mediana histórica (hasta ayer) del rango relativo de la primera barra,
    # usando solo valores de días hábiles anteriores -> sin mirar el futuro.
    daily_first_range = first_bar_range_rel.dropna()
    median_or_range_hist = daily_first_range.rolling(20, min_periods=5).median()
    # shift(1) para que el día actual no se compare contra sí mismo
    median_or_range_hist_shifted = median_or_range_hist.shift(1)
    median_or_range_full = median_or_range_hist_shifted.reindex(df.index).groupby(day_key).ffill()

    # Volumen medio histórico para la misma posición de sesión (misma barra
    # N del día), calculado SOLO con información pasada (shift(1) antes de
    # la ventana rolling).
    vol_by_pos = df["volume"].copy()
    avg_vol_same_slot = pd.Series(index=df.index, dtype=float)
    for p in pos_in_day.unique():
        mask = pos_in_day == p
        serie = vol_by_pos[mask]
        hist_avg = serie.shift(1).rolling(20, min_periods=5).mean()
        avg_vol_same_slot.loc[mask] = hist_avg.values

    vol_ratio = df["volume"] / avg_vol_same_slot

    out = pd.DataFrame(index=df.index)
    out["or_high"] = or_high
    out["or_low"] = or_low
    out["or_range_rel"] = or_range_rel
    out["median_or_range_hist"] = median_or_range_full
    out["vol_ratio"] = vol_ratio
    out["pos_in_day"] = pos_in_day
    return out


def generate_signals(df, entry_slots, vol_mult, min_or_range):
    ind = indicators(df, entry_slots, vol_mult, min_or_range)

    day_key = pd.Series(df.index.date, index=df.index)

    or_high = ind["or_high"]
    or_low = ind["or_low"]
    or_range_rel = ind["or_range_rel"]
    median_or_range_hist = ind["median_or_range_hist"]
    vol_ratio = ind["vol_ratio"]
    pos_in_day = ind["pos_in_day"]

    close = df["close"]

    in_entry_window = (pos_in_day >= 1) & (pos_in_day <= entry_slots)

    cond_breakout = close > or_high
    cond_vol = vol_ratio > vol_mult
    cond_or_range = or_range_rel >= (min_or_range * median_or_range_hist)

    raw_signal = in_entry_window & cond_breakout & cond_vol & cond_or_range
    raw_signal = raw_signal.fillna(False)

    # Máximo una entrada por día: nos quedamos con la primera barra elegible
    # de cada sesión.
    entries = pd.Series(False, index=df.index)
    already_entered_today = raw_signal.groupby(day_key).cumsum()
    first_true_mask = raw_signal & (already_entered_today == 1)
    entries = first_true_mask

    # Salida: invalidación del rango de apertura (close < OR_low) o última
    # barra de la sesión regular del día.
    invalidation = (close < or_low).fillna(False)

    last_bar_of_day = pos_in_day == (day_key.groupby(day_key).transform("count") - 1)

    exits = (invalidation | last_bar_of_day).fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits