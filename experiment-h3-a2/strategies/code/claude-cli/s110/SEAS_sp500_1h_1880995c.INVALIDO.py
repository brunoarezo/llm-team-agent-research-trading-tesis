import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dias_fin_mes": (1, 5, "int"),
    "dias_inicio_mes": (1, 5, "int"),
    "hora_apertura": (8, 11, "int"),
    "hora_cierre": (14, 18, "int"),
    "vol_mult": (1.2, 4.0, "float"),
}


def _session_masks(df, hora_apertura, hora_cierre):
    idx = df.index
    is_open_bar = idx.hour == hora_apertura
    is_close_bar = idx.hour == hora_cierre
    return is_open_bar, is_close_bar


def indicators(df, dias_fin_mes, dias_inicio_mes, hora_apertura, hora_cierre, vol_mult):
    idx = df.index
    day_key = idx.normalize()

    is_open_bar, is_close_bar = _session_masks(df, hora_apertura, hora_cierre)

    # Rango de la sesion diurna (open->close) por dia, usando solo barras ya cerradas
    day_series = pd.Series(day_key, index=idx)
    in_day_session = (idx.hour >= hora_apertura) & (idx.hour <= hora_cierre)

    high_masked = df["high"].where(in_day_session)
    low_masked = df["low"].where(in_day_session)

    day_high = high_masked.groupby(day_key).cummax()
    day_low = low_masked.groupby(day_key).cummin()
    day_range = (day_high - day_low)

    # Rango final del dia (valor conocido solo al cierre) para construir la media historica
    daily_final_range = day_range.groupby(day_key).transform("last")
    unique_days = pd.Series(day_range.groupby(day_key).last())
    avg_range_20 = unique_days.rolling(20, min_periods=5).mean().shift(1)
    avg_range_20_full = day_key.to_series().map(avg_range_20).values
    avg_range_20_full = pd.Series(avg_range_20_full, index=idx)

    # Ranking de dias con datos dentro de cada mes (para ventana de fin/inicio de mes)
    trading_days = pd.Series(day_key.unique()).sort_values()
    month_key = trading_days.dt.to_period("M")
    day_rank_in_month = trading_days.groupby(month_key).cumcount() + 1
    day_count_in_month = trading_days.groupby(month_key).transform("count")
    days_from_month_end = (day_count_in_month - day_rank_in_month)

    rank_df = pd.DataFrame({
        "day": trading_days.values,
        "rank_from_start": day_rank_in_month.values,
        "rank_from_end": days_from_month_end.values,
    }).set_index("day")

    is_end_window_day = rank_df["rank_from_end"] < dias_fin_mes
    is_start_window_day = rank_df["rank_from_start"] <= dias_inicio_mes

    day_key_series = pd.Series(day_key, index=idx)
    end_window_full = day_key_series.map(is_end_window_day).astype(bool)
    start_window_full = day_key_series.map(is_start_window_day).astype(bool)
    month_window = (end_window_full | start_window_full)

    weekday_full = pd.Series(idx.dayofweek, index=idx)
    is_friday = (weekday_full == 4)

    forcing_day = (month_window | is_friday)

    out = pd.DataFrame(index=idx)
    out["day_range_running"] = day_range
    out["avg_range_20"] = avg_range_20_full
    out["vol_ratio"] = day_range / avg_range_20_full.replace(0, np.nan)
    out["is_end_window_day"] = end_window_full
    out["is_start_window_day"] = start_window_full
    out["is_friday"] = is_friday
    out["forcing_day"] = forcing_day
    out["is_open_bar"] = is_open_bar
    out["is_close_bar"] = is_close_bar
    return out


def generate_signals(df, dias_fin_mes, dias_inicio_mes, hora_apertura, hora_cierre, vol_mult):
    ind = indicators(df, dias_fin_mes, dias_inicio_mes, hora_apertura, hora_cierre, vol_mult)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_close_bar = ind["is_close_bar"].values
    is_open_bar = ind["is_open_bar"].values
    forcing_day = ind["forcing_day"].values
    vol_ratio = ind["vol_ratio"].values

    vol_ok = ~(vol_ratio > vol_mult)  # NaN (sin historia suficiente) se trata como no filtrar

    entry_mask = is_close_bar & forcing_day & vol_ok
    entries.iloc[:] = entry_mask

    max_hold_bars = 30
    in_position = False
    bars_held = 0

    entries_arr = entries.values
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if is_open_bar[i] or bars_held >= max_hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                continue

        if entries_arr[i] and not in_position:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits