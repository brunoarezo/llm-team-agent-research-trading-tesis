import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_rango": (1.2, 3.5, "float"),
    "hold_bars": (2, 8, "int"),
    "stop_atr": (0.5, 3.5, "float"),
    "atr_period": (10, 30, "int"),
    "vol_lookback": (10, 40, "int"),
}


def _prev_day_close_open_range(df):
    """Para cada barra, obtiene el open/close/rango del día calendario previo
    (usando solo información disponible al cierre de ese día previo)."""
    day = df.index.normalize()
    day_open = df["open"].groupby(day).transform("first")
    day_close = df["close"].groupby(day).transform("last")
    day_high = df["high"].groupby(day).transform("max")
    day_low = df["low"].groupby(day).transform("min")
    day_range = day_high - day_low

    day_codes = pd.Series(day.values, index=df.index)
    unique_days = pd.Index(day_codes.unique()).sort_values()

    day_open_by_day = pd.Series(day_open.values, index=day_codes.values).groupby(level=0).first()
    day_close_by_day = pd.Series(day_close.values, index=day_codes.values).groupby(level=0).first()
    day_range_by_day = pd.Series(day_range.values, index=day_codes.values).groupby(level=0).first()

    day_open_by_day = day_open_by_day.reindex(unique_days)
    day_close_by_day = day_close_by_day.reindex(unique_days)
    day_range_by_day = day_range_by_day.reindex(unique_days)

    prev_open = day_open_by_day.shift(1)
    prev_close = day_close_by_day.shift(1)
    prev_range = day_range_by_day.shift(1)

    prev_open_full = day_codes.map(prev_open)
    prev_close_full = day_codes.map(prev_close)
    prev_range_full = day_codes.map(prev_range)

    return prev_open_full, prev_close_full, prev_range_full, day_codes


def indicators(df, k_rango, hold_bars, stop_atr, atr_period, vol_lookback):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_open, prev_close, prev_range, day_codes = _prev_day_close_open_range(df)

    prev_day_return = prev_close - prev_open
    prev_day_up = (prev_day_return > 0).astype(float)

    # rango medio de los ultimos vol_lookback dias completos, calculado por dia
    # y mapeado hacia adelante (solo usa dias ya cerrados)
    day_range_by_day = prev_range.groupby(day_codes).first() if False else None
    # reconstruir serie por dia unica de rango previo para promediar
    unique_days = pd.Index(day_codes.unique()).sort_values()
    day_high = high.groupby(day_codes).transform("max")
    day_low = low.groupby(day_codes).transform("min")
    day_range_series = (day_high - day_low)
    day_range_by_day_unique = pd.Series(day_range_series.values, index=day_codes.values).groupby(level=0).first()
    day_range_by_day_unique = day_range_by_day_unique.reindex(unique_days)
    avg_range_by_day = day_range_by_day_unique.rolling(vol_lookback, min_periods=vol_lookback).mean().shift(1)
    avg_range_full = day_codes.map(avg_range_by_day)

    range_ratio = prev_range / avg_range_full

    # dia de la semana de la barra actual (0=lunes,...,4=viernes)
    weekday = pd.Series(df.index.dayofweek, index=df.index)

    # primera barra del dia (bloque asiatico)
    is_first_bar_of_day = (day_codes != day_codes.shift(1)).astype(float)
    is_first_bar_of_day.iloc[0] = 1.0

    # ATR de atr_period
    prev_close_bar = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close_bar).abs(),
        (low - prev_close_bar).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame(index=df.index)
    out["prev_day_open"] = prev_open
    out["prev_day_close"] = prev_close
    out["prev_day_return"] = prev_day_return
    out["prev_day_up"] = prev_day_up
    out["prev_day_range"] = prev_range
    out["avg_range_20d"] = avg_range_full
    out["range_ratio"] = range_ratio
    out["weekday"] = weekday.astype(float)
    out["is_first_bar_of_day"] = is_first_bar_of_day
    out["atr"] = atr
    return out


def generate_signals(df, k_rango, hold_bars, stop_atr, atr_period, vol_lookback):
    ind = indicators(df, k_rango, hold_bars, stop_atr, atr_period, vol_lookback)

    valid_day = ind["weekday"].isin([1.0, 2.0, 3.0])  # martes, miercoles, jueves
    is_first_bar = ind["is_first_bar_of_day"] == 1.0
    prev_up = ind["prev_day_up"] == 1.0
    range_ok = ind["range_ratio"] <= k_rango
    has_data = ind["avg_range_20d"].notna() & ind["prev_day_return"].notna() & ind["atr"].notna()

    entries = (valid_day & is_first_bar & prev_up & range_ok & has_data).fillna(False)

    n = len(df)
    close = df["close"].values
    low = df["low"].values
    atr_vals = ind["atr"].values
    entries_arr = entries.values

    exits_arr = np.zeros(n, dtype=bool)

    entry_price = np.nan
    entry_atr = np.nan
    bars_since_entry = -1
    in_position = False

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            stop_level = entry_price - stop_atr * entry_atr
            hit_stop = low[i] <= stop_level if not math.isnan(stop_level) else False
            time_exit = bars_since_entry >= hold_bars
            if hit_stop or time_exit:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_since_entry = -1
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_price = close[i]
            entry_atr = atr_vals[i]
            bars_since_entry = 0

    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits