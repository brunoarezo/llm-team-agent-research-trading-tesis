import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_days": (2, 6, "int"),
    "hold_bars": (1, 8, "int"),
}


def _broker_day_start_mask(df):
    # Jornada de broker: 00:00 a 23:00. Detecta el inicio de cada jornada.
    hours = df.index.hour
    is_new_day = (hours == 0)
    return is_new_day


def _completed_day_high(df, n_days):
    # Para cada barra, calcula el maximo high de las n_days jornadas de
    # broker COMPLETAS inmediatamente anteriores, materializado antes de
    # evaluar la barra (sin usar datos de la jornada en curso).
    hours = df.index.hour
    dates = df.index.normalize()

    # id de jornada de broker: cada dia natural de broker (asumiendo que el
    # indice ya esta en hora de broker) es una jornada completa de 00 a 23.
    day_id = dates.values

    # Maximo high por jornada de broker.
    day_high = df.groupby(day_id)["high"].max()
    day_high_series = pd.Series(day_high)

    # Lista ordenada de dias unicos en el orden en que aparecen.
    unique_days = pd.Series(day_id).drop_duplicates().to_numpy()
    day_to_idx = {d: i for i, d in enumerate(unique_days)}

    # Para cada barra, el indice de dia correspondiente.
    bar_day_idx = np.array([day_to_idx[d] for d in day_id])

    # H para la jornada k = max(day_high[k-n_days : k]) usando solo jornadas
    # completas anteriores (no incluye la jornada en curso k).
    day_high_arr = day_high_series.loc[unique_days].to_numpy()
    n_unique_days = len(unique_days)

    H_per_day = np.full(n_unique_days, np.nan)
    for k in range(n_unique_days):
        start = max(0, k - n_days)
        end = k  # excluye la jornada actual k, solo jornadas completas previas
        if end > start:
            H_per_day[k] = np.max(day_high_arr[start:end])

    H_bar = H_per_day[bar_day_idx]
    return pd.Series(H_bar, index=df.index)


def indicators(df, n_days, hold_bars):
    H = _completed_day_high(df, n_days)
    close = df["close"]
    prev_close = close.shift(1)

    broker_hour = df.index.hour
    in_window = (broker_hour >= 13) & (broker_hour <= 19)

    cross_up = (close > H) & (prev_close <= H)

    out = pd.DataFrame(index=df.index)
    out["H"] = H
    out["close"] = close
    out["prev_close"] = prev_close
    out["in_window"] = in_window.astype(float)
    out["cross_up"] = cross_up.astype(float)
    out["broker_hour"] = broker_hour.astype(float)
    return out


def generate_signals(df, n_days, hold_bars):
    close = df["close"]
    prev_close = close.shift(1)
    H = _completed_day_high(df, n_days)

    broker_hour = df.index.hour
    in_window = (broker_hour >= 13) & (broker_hour <= 19)

    cross_up = (close > H) & (prev_close <= H) & in_window & H.notna()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    dates = df.index.normalize().values
    close_arr = close.to_numpy()
    cross_arr = cross_up.to_numpy()
    H_arr = H.to_numpy()

    in_position = False
    entry_H = np.nan
    bars_held = 0
    entered_this_day = False
    current_day = None

    for i in range(n):
        day = dates[i]
        if day != current_day:
            current_day = day
            entered_this_day = False

        if in_position:
            bars_held += 1
            close_below = close_arr[i] < entry_H
            hold_done = bars_held >= hold_bars
            if close_below or hold_done:
                exits[i] = True
                in_position = False
                entry_H = np.nan
                bars_held = 0
            continue

        if (not in_position) and (not entered_this_day) and cross_arr[i]:
            entries[i] = True
            in_position = True
            entry_H = H_arr[i]
            bars_held = 0
            entered_this_day = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits