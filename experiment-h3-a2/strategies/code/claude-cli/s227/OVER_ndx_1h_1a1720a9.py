import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_dias": (5, 30, "int"),
    "rango_max": (0.3, 1.5, "float"),
}


def _daily_context(df, atr_dias):
    day_id = pd.Series(df.index.date, index=df.index, name="day_id")

    daily_high = df["high"].groupby(day_id).max()
    daily_low = df["low"].groupby(day_id).min()
    daily_range = (daily_high - daily_low).sort_index()

    daily_atr = daily_range.rolling(window=atr_dias, min_periods=atr_dias).mean()

    prev_day_range = daily_range.shift(1)
    prev_day_atr = daily_atr.shift(1)

    full_prev_range = day_id.map(prev_day_range)
    full_prev_atr = day_id.map(prev_day_atr)
    full_ratio = full_prev_range / full_prev_atr

    grp = day_id.groupby(day_id)
    pos_in_day = grp.cumcount()
    day_size = grp.transform("size")
    is_last_of_day = (pos_in_day + 1) == day_size
    is_first_of_day = pos_in_day == 0

    return full_prev_range, full_prev_atr, full_ratio, is_first_of_day, is_last_of_day


def indicators(df, atr_dias, rango_max):
    full_prev_range, full_prev_atr, full_ratio, _, _ = _daily_context(df, atr_dias)

    out = pd.DataFrame(index=df.index)
    out["rango_dia_previo"] = full_prev_range
    out["atr_rango_diario"] = full_prev_atr
    out["ratio_rango_atr"] = full_ratio
    out["distancia_a_umbral"] = rango_max - full_ratio
    return out


def generate_signals(df, atr_dias, rango_max):
    _, _, full_ratio, is_first_of_day, is_last_of_day = _daily_context(df, atr_dias)

    valid_ratio = full_ratio.notna()
    entries = is_last_of_day & valid_ratio & (full_ratio < rango_max)

    exits = is_first_of_day.copy()
    if len(exits) > 0:
        exits.iloc[0] = False

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits