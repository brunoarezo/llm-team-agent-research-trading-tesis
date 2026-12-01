import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_slot": (1, 6, "int"),
    "hold_bars": (1, 10, "int"),
    "vol_n": (5, 40, "int"),
    "stop_n": (3, 30, "int"),
}


def indicators(df, entry_slot, hold_bars, vol_n, stop_n):
    idx = df.index

    weekday = pd.Series(idx.weekday, index=idx)
    hour = pd.Series(idx.hour, index=idx)
    date_norm = pd.Series(idx.normalize(), index=idx)

    # Posicion del bar dentro del dia, contada desde el final, usando el
    # calendario FIJO de horas de sesion observado en los datos (conocido de
    # antemano, no depende de barras futuras: la hora de una barra se sabe
    # desde que se abre).
    unique_hours = np.sort(pd.unique(hour.values))
    hour_rank = {h: r for r, h in enumerate(unique_hours)}
    n_slots = len(unique_hours)
    slot_rank = hour.map(hour_rank)
    bars_from_day_end = (n_slots - 1) - slot_rank

    # Dias habiles distintos observados en la semana ISO en curso, hasta la
    # barra actual inclusive (solo mira hacia atras: shift(1) dentro del
    # grupo semanal, nunca hacia adelante).
    iso = idx.isocalendar()
    week_id = pd.Series(
        iso["year"].astype(str) + "-" + iso["week"].astype(str), index=idx
    )
    prev_date = date_norm.groupby(week_id).shift(1)
    is_new_day = (date_norm != prev_date).astype(int)
    business_days_so_far = is_new_day.groupby(week_id).cumsum()

    volume = df["volume"]
    vol_ma_prev = volume.shift(1).rolling(vol_n, min_periods=vol_n).mean()
    vol_ratio = volume / vol_ma_prev

    low = df["low"]
    low_min_stop = low.shift(1).rolling(stop_n, min_periods=stop_n).min()

    is_fri = (weekday == 4).astype(int)
    # Semana ya acortada detectada de forma causal: al llegar al jueves ya
    # se sabe cuantos dias distintos hubo lunes-jueves (informacion pasada).
    is_thu_shortened = ((weekday == 3) & (business_days_so_far < 4)).astype(int)
    entry_day = ((is_fri == 1) | (is_thu_shortened == 1)).astype(int)
    entry_position = (bars_from_day_end == (entry_slot - 1)).astype(int)

    out = pd.DataFrame(index=idx)
    out["weekday"] = weekday
    out["bars_from_day_end"] = bars_from_day_end
    out["business_days_so_far"] = business_days_so_far
    out["vol_ma_prev"] = vol_ma_prev
    out["vol_ratio"] = vol_ratio
    out["low_min_stop"] = low_min_stop
    out["entry_day"] = entry_day
    out["entry_position"] = entry_position
    return out


def generate_signals(df, entry_slot, hold_bars, vol_n, stop_n):
    ind = indicators(df, entry_slot, hold_bars, vol_n, stop_n)

    volume = df["volume"]
    vol_filter = (volume < ind["vol_ma_prev"]) & ind["vol_ma_prev"].notna()
    raw_entry = (
        (ind["entry_day"] == 1) & (ind["entry_position"] == 1) & vol_filter
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    close = df["close"].values
    low_min_stop = ind["low_min_stop"].values
    entry_idx = np.where(raw_entry.values)[0]

    for i in entry_idx:
        entries.iloc[i] = True
        stop_level = low_min_stop[i]
        end = min(i + hold_bars, n - 1)
        exit_idx = end
        # Recorre hacia adelante desde la propia entrada: en cada paso solo
        # usa el cierre ya materializado de esa barra frente a un umbral fijo
        # calculado con datos previos a la entrada (sin mirar al futuro).
        for j in range(i + 1, end + 1):
            if not np.isnan(stop_level) and close[j] < stop_level:
                exit_idx = j
                break
        exits.iloc[exit_idx] = True

    return entries, exits