import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k": (2, 8, "int"),                 # nro de barras de 1h de la ventana de mañana (desde las 07:00 UTC)
    "umbral_bajo": (0.1, 0.5, "float"), # posicion maxima del cierre dentro del rango de mañana para entrar
    "n_ref": (10, 60, "int"),           # sesiones previas usadas como referencia de mediana del rango
    "hold_bars": (3, 24, "int"),        # barras maximas en posicion
    "stop_frac": (0.1, 1.0, "float"),   # stop como fraccion del rango_manana por debajo del minimo
}


def _session_levels(df, k):
    """Calcula, de forma causal, el rango de la ventana de mañana (07:00 UTC
    + k barras) para cada dia y lo expone a partir de la primera barra
    posterior al cierre de esa ventana. Devuelve series alineadas con df,
    con NaN mientras la ventana del dia no se ha cerrado todavia."""
    hour = df.index.hour
    day = df.index.normalize()
    entry_hour = 7 + k

    window_mask = (hour >= 7) & (hour < entry_hour)
    last_hour_mask = window_mask & (hour == entry_hour - 1)

    win_high = df["high"].where(window_mask)
    win_low = df["low"].where(window_mask)
    win_count = pd.Series(window_mask.astype(int), index=df.index)

    grp = day[window_mask]
    day_high = win_high.dropna().groupby(day[window_mask.values & win_high.notna().values]).max() \
        if False else win_high.groupby(day).max()
    day_low = win_low.groupby(day).min()
    day_n = win_count.groupby(day).sum()

    last_close = df["close"].where(last_hour_mask).groupby(day).max()

    complete = day_n >= k
    day_high = day_high.where(complete)
    day_low = day_low.where(complete)
    last_close = last_close.where(complete)

    rango_day = (day_high - day_low).where(lambda s: s > 0)
    pos_day = (last_close - day_low) / rango_day

    median_ref_day = rango_day.shift(1).rolling(
        window=int(len(rango_day)) if False else 1000, min_periods=1
    )  # placeholder, se reemplaza abajo con n_ref real fuera de esta funcion

    return {
        "day_high": day_high,
        "day_low": day_low,
        "rango_day": rango_day,
        "pos_day": pos_day,
        "entry_hour": entry_hour,
        "hour": hour,
        "day": day,
    }


def indicators(df, k, umbral_bajo, n_ref, hold_bars, stop_frac):
    hour = df.index.hour
    day = df.index.normalize()
    entry_hour = 7 + k

    window_mask = (hour >= 7) & (hour < entry_hour)
    last_hour_mask = window_mask & (hour == entry_hour - 1)

    win_high = df["high"].where(window_mask)
    win_low = df["low"].where(window_mask)
    win_count = pd.Series(window_mask.astype(int), index=df.index)

    day_high = win_high.groupby(day).max()
    day_low = win_low.groupby(day).min()
    day_n = win_count.groupby(day).sum()
    last_close = df["close"].where(last_hour_mask).groupby(day).max()

    complete = day_n >= k
    day_high = day_high.where(complete)
    day_low = day_low.where(complete)
    last_close = last_close.where(complete)

    rango_day = (day_high - day_low)
    rango_day = rango_day.where(rango_day > 0)
    pos_day = (last_close - day_low) / rango_day

    # mediana del rango de sesiones ANTERIORES (shift evita usar la sesion actual)
    median_ref_day = rango_day.shift(1).rolling(
        window=n_ref, min_periods=max(3, n_ref // 3)
    ).median()

    mid_day = day_low + rango_day / 2.0
    stop_day = day_low - stop_frac * rango_day

    # las cantidades del dia solo se conocen a partir de la barra siguiente
    # al cierre de la ventana de mañana (entry_hour); antes de eso, NaN.
    known_mask = hour >= entry_hour

    def _map(daily_series):
        mapped = daily_series.reindex(day).values
        out = pd.Series(mapped, index=df.index, dtype=float)
        out[~known_mask] = np.nan
        return out

    rango_manana = _map(rango_day)
    pos = _map(pos_day)
    min_low = _map(day_low)
    mid_point = _map(mid_day)
    stop_level = _map(stop_day)
    median_ref = _map(median_ref_day)

    out = pd.DataFrame(
        {
            "rango_manana": rango_manana,
            "pos": pos,
            "min_low": min_low,
            "mid_point": mid_point,
            "stop_level": stop_level,
            "median_ref": median_ref,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, umbral_bajo, n_ref, hold_bars, stop_frac):
    ind = indicators(df, k, umbral_bajo, n_ref, hold_bars, stop_frac)
    hour = df.index.hour
    entry_hour = 7 + k

    raw_entry = (
        (hour == entry_hour)
        & ind["pos"].notna()
        & (ind["pos"] <= umbral_bajo)
        & ind["median_ref"].notna()
        & (ind["rango_manana"] > ind["median_ref"])
        & ind["mid_point"].notna()
        & ind["stop_level"].notna()
    ).values

    close = df["close"].values
    mid = ind["mid_point"].values
    stop = ind["stop_level"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    cur_mid = np.nan
    cur_stop = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False
            if not np.isnan(cur_mid) and close[i] >= cur_mid:
                exit_now = True
            if not np.isnan(cur_stop) and close[i] <= cur_stop:
                exit_now = True
            if bars_held >= hold_bars:
                exit_now = True
            if exit_now:
                exits[i] = True
                in_position = False
                bars_held = 0
                cur_mid = np.nan
                cur_stop = np.nan
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
                cur_mid = mid[i]
                cur_stop = stop[i]

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)