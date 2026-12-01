import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (7, 10, "int"),
    "prev_bars": (2, 12, "int"),
    "hold_bars": (1, 6, "int"),
    "day_set": (0, 2, "int"),
}

def _allowed_days(day_set):
    # 0 -> lunes; 1 -> lunes-martes; 2 -> lunes-miercoles
    return list(range(0, day_set + 1))

def indicators(df, entry_hour, prev_bars, hold_bars, day_set):
    close = df["close"]

    # Retorno acumulado de las ultimas prev_bars barras cerradas (sin usar la barra actual futura)
    cum_ret = close.pct_change(periods=prev_bars)

    hour = df.index.hour
    dow = df.index.dayofweek

    is_entry_hour = pd.Series(hour == entry_hour, index=df.index)
    allowed = _allowed_days(day_set)
    is_allowed_day = pd.Series(np.isin(dow, allowed), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["cum_ret_prev"] = cum_ret
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["is_allowed_day"] = is_allowed_day.astype(float)
    out["day_of_week"] = dow.astype(float)
    return out

def generate_signals(df, entry_hour, prev_bars, hold_bars, day_set):
    ind = indicators(df, entry_hour, prev_bars, hold_bars, day_set)

    cum_ret = ind["cum_ret_prev"]
    is_entry_hour = ind["is_entry_hour"] > 0.5
    is_allowed_day = ind["is_allowed_day"] > 0.5

    valid = cum_ret.notna()
    condicion_apreciacion_chf = cum_ret < 0  # usdchf cayo -> franco se aprecio

    entries = is_entry_hour & is_allowed_day & condicion_apreciacion_chf & valid
    entries = entries.fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=df.index)
    day_arr = df.index.normalize().to_numpy()

    for i in entry_idx:
        target = i + hold_bars
        if target >= n:
            target = n - 1
        # no cruzar de dia de negociacion: recortar al ultimo indice del mismo dia
        entry_day = day_arr[i]
        j = target
        while j > i and day_arr[j] != entry_day:
            j -= 1
        if j <= i:
            j = i  # fallback minimo, se cerrara igualmente en la barra siguiente disponible
        exits.iloc[j] = True

    exits = exits & (~entries)  # evitar solapar entrada y salida en la misma barra por seguridad
    # Si por recorte j == i, forzamos la salida a la barra siguiente para no dejar la senal vacia
    if exits.sum() < len(entry_idx):
        for i in entry_idx:
            target = i + hold_bars
            if target >= n:
                target = n - 1
            entry_day = day_arr[i]
            j = target
            while j > i and day_arr[j] != entry_day:
                j -= 1
            if j <= i and i + 1 < n:
                j = i + 1
            if 0 <= j < n:
                exits.iloc[j] = True

    return entries, exits