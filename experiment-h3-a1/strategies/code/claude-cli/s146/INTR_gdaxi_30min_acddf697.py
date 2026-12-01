import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_barras": (1, 6, "int"),
    "hora_cierre": (14.5, 18.5, "float"),
    "rango_mult": (0.3, 2.0, "float"),
    "rango_n": (5, 40, "int"),
    "hold_bars": (1, 6, "int"),
}


def _session_features(df, rango_n, hora_cierre):
    day = pd.Series(df.index.normalize(), index=df.index)

    bar_hour = pd.Series(
        df.index.hour + df.index.minute / 60.0, index=df.index, dtype="float64"
    )

    # Rango de la sesion en curso, usando solo barras ya cerradas (excluye la barra actual)
    high_cummax = df.groupby(day)["high"].cummax()
    high_cummax_prev = high_cummax.groupby(day).shift(1)
    low_cummin = df.groupby(day)["low"].cummin()
    low_cummin_prev = low_cummin.groupby(day).shift(1)
    session_range_so_far = high_cummax_prev - low_cummin_prev

    # Rango total de cada dia (solo se conoce al cierre de ese dia) y mediana de los
    # rango_n dias PREVIOS (shift(1) excluye el dia en curso)
    daily_high = df.groupby(day)["high"].max()
    daily_low = df.groupby(day)["low"].min()
    daily_range = daily_high - daily_low
    median_range_by_day = (
        daily_range.rolling(rango_n, min_periods=rango_n).median().shift(1)
    )
    session_range_median_prev = day.map(median_range_by_day)

    H_grid = round(hora_cierre * 2.0) / 2.0
    range_ratio = session_range_so_far / session_range_median_prev

    return day, bar_hour, session_range_so_far, session_range_median_prev, range_ratio, H_grid


def indicators(df, ventana_barras, hora_cierre, rango_mult, rango_n, hold_bars):
    day, bar_hour, session_range_so_far, session_range_median_prev, range_ratio, H_grid = (
        _session_features(df, rango_n, hora_cierre)
    )

    window_hours = ventana_barras * 0.5
    window_start = H_grid - window_hours

    out = pd.DataFrame(index=df.index)
    out["bar_hour"] = bar_hour
    out["session_range_so_far"] = session_range_so_far
    out["session_range_median_prev"] = session_range_median_prev
    out["range_ratio"] = range_ratio
    out["window_start_hour"] = window_start
    out["hora_cierre_grid"] = H_grid
    return out


def generate_signals(df, ventana_barras, hora_cierre, rango_mult, rango_n, hold_bars):
    day, bar_hour, session_range_so_far, session_range_median_prev, _, H_grid = (
        _session_features(df, rango_n, hora_cierre)
    )

    window_hours = ventana_barras * 0.5
    window_start = H_grid - window_hours

    condition_time = (bar_hour >= window_start) & (bar_hour < H_grid)

    range_filter = (
        session_range_so_far.notna()
        & session_range_median_prev.notna()
        & (session_range_so_far < rango_mult * session_range_median_prev)
    )

    entry_raw = (condition_time & range_filter).fillna(False)

    # Solo la primera barra que cumple la condicion en cada dia abre operacion
    entries = (entry_raw & (entry_raw.groupby(day).cumsum() == 1)).fillna(False).astype(bool)

    # Numero de barra dentro del dia, para contar barras desde la entrada
    bar_idx_in_day = df.groupby(day).cumcount()
    entry_bar_number = bar_idx_in_day.where(entries)
    entry_bar_number_ffill = entry_bar_number.groupby(day).ffill()
    bars_since_entry = bar_idx_in_day - entry_bar_number_ffill

    exit_hold = bars_since_entry.fillna(-1) >= hold_bars

    exit_close_bar = pd.Series(
        np.isclose(bar_hour.values, H_grid, atol=1e-9), index=df.index
    )

    exits = (exit_hold | exit_close_bar).fillna(False).astype(bool)

    return entries, exits