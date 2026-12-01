import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (8, 18, "int"),
    "umbral_tramo": (0.2, 1.5, "float"),
    "vent_atr": (10, 150, "int"),
    "hold_bars": (1, 8, "int"),
}


def _daily_session_calcs(df, vent_atr):
    idx = df.index
    day = idx.normalize()

    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=vent_atr, min_periods=vent_atr).mean()

    close_ma = close.rolling(window=vent_atr, min_periods=vent_atr).mean()

    df_day = pd.DataFrame(index=idx)
    df_day["day"] = day
    df_day["close"] = close

    first_close_of_day = df_day.groupby("day")["close"].transform("first")

    return atr, close_ma, first_close_of_day, day


def indicators(df, hora_entrada, umbral_tramo, vent_atr, hold_bars):
    atr, close_ma, first_close_of_day, day = _daily_session_calcs(df, vent_atr)

    close = df["close"]
    hour = df.index.hour

    is_entry_hour = hour == hora_entrada

    es_tramo_europeo = hour < hora_entrada

    close_tramo = close.where(es_tramo_europeo)
    close_tramo_filled = close_tramo.groupby(day).ffill()

    retorno_tramo = close_tramo_filled - first_close_of_day

    umbral_abs = umbral_tramo * atr

    por_encima_media = close_tramo_filled > close_tramo_filled.groupby(day).transform(
        lambda s: s.rolling(window=vent_atr, min_periods=1).mean()
    )

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["close_ma"] = close_ma
    out["retorno_tramo"] = retorno_tramo
    out["umbral_abs"] = umbral_abs
    out["por_encima_media"] = por_encima_media.astype(float)
    out["is_entry_hour"] = is_entry_hour.astype(float)

    return out


def generate_signals(df, hora_entrada, umbral_tramo, vent_atr, hold_bars):
    ind = indicators(df, hora_entrada, umbral_tramo, vent_atr, hold_bars)

    close = df["close"]
    low = df["low"]
    hour = df.index.hour
    day = df.index.normalize()

    retorno_valido = ind["retorno_tramo"] > ind["umbral_abs"]
    condicion = (
        (ind["is_entry_hour"] > 0.5)
        & retorno_valido
        & (ind["por_encima_media"] > 0.5)
        & ind["atr"].notna()
        & ind["retorno_tramo"].notna()
    )

    ya_disparo_hoy = pd.Series(False, index=df.index)
    disparado_por_dia = {}
    cond_values = condicion.values
    day_values = day.values
    result_entries = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        d = day_values[i]
        if cond_values[i] and not disparado_por_dia.get(d, False):
            result_entries[i] = True
            disparado_por_dia[d] = True

    entries = pd.Series(result_entries, index=df.index)

    exits = pd.Series(False, index=df.index)

    n = len(df)
    prev_low = low.shift(1)

    in_position = False
    entry_idx = -1
    stop_level = np.nan
    entry_day = None

    entries_vals = entries.values
    close_vals = close.values
    prev_low_vals = prev_low.values
    day_arr = day.values

    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_since_entry = i - entry_idx
            day_changed = day_arr[i] != entry_day
            stop_hit = (not np.isnan(stop_level)) and (close_vals[i] < stop_level)
            time_hit = bars_since_entry >= hold_bars

            if day_changed or stop_hit or time_hit:
                exits_vals[i] = True
                in_position = False
                entry_idx = -1
                stop_level = np.nan
                entry_day = None

        if entries_vals[i] and not in_position:
            in_position = True
            entry_idx = i
            entry_day = day_arr[i]
            stop_level = prev_low_vals[i] if i > 0 else np.nan

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits