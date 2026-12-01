import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (1, 3, "int"),
    "start_hour": (9, 14, "int"),
    "filter_n": (10, 60, "int"),
    "hold_bars": (4, 20, "int"),
    "stop_n": (5, 40, "int"),
}


def indicators(df, entry_dow, start_hour, filter_n, hold_bars, stop_n):
    close = df["close"]
    low = df["low"]

    sma_filter = close.rolling(window=filter_n, min_periods=filter_n).mean()
    stop_level = low.shift(1).rolling(window=stop_n, min_periods=stop_n).min()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma_filter"] = sma_filter
    out["stop_level"] = stop_level
    out["dow"] = dow
    out["hour"] = hour
    out["above_filter"] = (close > sma_filter).astype(float)
    return out


def generate_signals(df, entry_dow, start_hour, filter_n, hold_bars, stop_n):
    close = df["close"]
    n = len(df)

    ind = indicators(df, entry_dow, start_hour, filter_n, hold_bars, stop_n)
    sma_filter = ind["sma_filter"]
    stop_level = ind["stop_level"]
    dow = ind["dow"]
    hour = ind["hour"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_dow = dow == entry_dow
    is_hour_ok = hour >= start_hour
    is_trend_ok = close > sma_filter

    candidate = is_dow & is_hour_ok & is_trend_ok & sma_filter.notna() & stop_level.notna()

    # Detectar la primera barra candidata de cada semana (evita múltiples
    # entradas dentro del mismo día/semana), usando isocalendar week+year.
    iso = df.index.isocalendar()
    week_key = iso["year"].astype(str) + "-" + iso["week"].astype(str)

    in_position = False
    exit_idx = -1
    last_week_used = None

    close_vals = close.values
    stop_vals = stop_level.values
    cand_vals = candidate.values
    week_vals = week_key.values

    for i in range(n):
        if in_position:
            hit_time_exit = i >= exit_idx
            hit_stop = close_vals[i] < stop_vals[entry_i] if not np.isnan(stop_vals[entry_i]) else False
            if hit_time_exit or hit_stop:
                exits.iloc[i] = True
                in_position = False
            continue

        if cand_vals[i] and week_vals[i] != last_week_used:
            entries.iloc[i] = True
            in_position = True
            entry_i = i
            exit_idx = i + hold_bars
            last_week_used = week_vals[i]

    return entries, exits