import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "roll_ini": (3, 10, "int"),
    "roll_fin": (7, 14, "int"),
    "last_n": (3, 15, "int"),
    "hold_bars": (2, 12, "int"),
}


def _business_day_index(df):
    # Índice (1-based) del día hábil dentro del mes, contado sobre las fechas
    # que realmente aparecen en el df (proxy de "días hábiles completados").
    dates = df.index.normalize()
    day_series = pd.Series(dates, index=df.index)
    unique_days = pd.Index(day_series.unique()).sort_values()
    day_rank = pd.Series(range(1, len(unique_days) + 1), index=unique_days)
    # reinicia el conteo cada mes
    month_key = unique_days.to_period("M")
    rank_in_month = pd.Series(index=unique_days, dtype=float)
    for m in pd.unique(month_key):
        mask = month_key == m
        days_m = unique_days[mask]
        rank_in_month.loc[days_m] = range(1, len(days_m) + 1)
    bday_idx = day_series.map(rank_in_month)
    return bday_idx


def indicators(df, roll_ini, roll_fin, last_n, hold_bars):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    bar_return = close.pct_change()

    # mínimo y máximo de las last_n barras PREVIAS (excluye la barra actual)
    prior_min = low.shift(1).rolling(window=last_n, min_periods=last_n).min()
    prior_max = high.shift(1).rolling(window=last_n, min_periods=last_n).max()

    bday_idx = _business_day_index(df)
    in_roll_window = (bday_idx >= roll_ini) & (bday_idx <= roll_fin)

    weakness = (bar_return < 0) & (close < prior_min)

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["prior_min"] = prior_min
    out["prior_max"] = prior_max
    out["bday_idx"] = bday_idx
    out["in_roll_window"] = in_roll_window.astype(float)
    out["weakness"] = weakness.astype(float)
    return out


def generate_signals(df, roll_ini, roll_fin, last_n, hold_bars):
    ind = indicators(df, roll_ini, roll_fin, last_n, hold_bars)

    close = df["close"]
    n = len(df)

    in_roll_window = ind["in_roll_window"].astype(bool)
    weakness = ind["weakness"].astype(bool)
    prior_max = ind["prior_max"]
    bday_idx = ind["bday_idx"]

    raw_entry = in_roll_window & weakness & prior_max.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    position_open = False
    entry_pos = -1
    entry_prior_max = np.nan

    close_arr = close.values
    prior_max_arr = prior_max.values
    raw_entry_arr = raw_entry.values
    bday_idx_arr = bday_idx.values

    for i in range(n):
        if position_open:
            bars_held = i - entry_pos
            end_of_roll = bday_idx_arr[i] > roll_fin
            price_breakout = (not np.isnan(entry_prior_max)) and (close_arr[i] > entry_prior_max)
            time_exit = bars_held >= hold_bars

            if end_of_roll or price_breakout or time_exit:
                exits.iat[i] = True
                position_open = False
                entry_pos = -1
                entry_prior_max = np.nan
            continue

        # solo se evalúa una nueva entrada si no hay posición abierta
        if raw_entry_arr[i]:
            entries.iat[i] = True
            position_open = True
            entry_pos = i
            entry_prior_max = prior_max_arr[i]

    return entries, exits