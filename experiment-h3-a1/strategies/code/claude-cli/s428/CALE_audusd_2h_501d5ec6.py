import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (4, 14, "int"),
    "exit_hour": (14, 23, "int"),
    "require_asia_weak": (0, 1, "int"),
}


def _effective_hours(entry_hour, exit_hour):
    # Las barras del timeframe 2h solo existen en horas pares (0,2,4,...,22).
    # Redondeamos hacia abajo al múltiplo de 2 más cercano para que cualquier
    # valor entero del espacio de parámetros caiga siempre en una barra real.
    entry_eff = (int(entry_hour) // 2) * 2
    exit_eff = (int(exit_hour) // 2) * 2
    entry_eff = min(max(entry_eff, 0), 22)
    exit_eff = min(max(exit_eff, 0), 22)
    return entry_eff, exit_eff


def indicators(df, entry_hour, exit_hour, require_asia_weak):
    idx = df.index
    close = df["close"]
    hour = idx.hour
    day_key = idx.floor("D")

    entry_eff, exit_eff = _effective_hours(entry_hour, exit_hour)
    pre_hour = (entry_eff - 2) % 24  # hora de la barra anterior a la entrada

    # Cierre de la barra de las 00:00 UTC, propagado (ffill) dentro del mismo
    # día: en el momento de la barra de entrada ese valor ya es pasado.
    c0 = close.where(hour == 0)
    c0_ffill = c0.groupby(day_key).ffill()

    # Cierre de la barra inmediatamente anterior a la de entrada (fin de la
    # sesión asiática observable), también ffill intradía.
    c_pre = close.where(hour == pre_hour)
    c_pre_ffill = c_pre.groupby(day_key).ffill()

    asia_return = (c_pre_ffill / c0_ffill) - 1.0
    asia_return = asia_return.reindex(idx)

    out = pd.DataFrame(index=idx)
    out["hour"] = hour
    out["asia_return"] = asia_return
    out["is_entry_hour"] = (hour == entry_eff).astype(int)
    out["is_exit_hour"] = (hour == exit_eff).astype(int)
    out["is_business_day"] = (idx.dayofweek < 5).astype(int)
    return out


def generate_signals(df, entry_hour, exit_hour, require_asia_weak):
    ind = indicators(df, entry_hour, exit_hour, require_asia_weak)

    is_entry_bar = ind["is_entry_hour"] == 1
    is_exit_bar = ind["is_exit_hour"] == 1
    is_business_day = ind["is_business_day"] == 1

    asia_weak = (ind["asia_return"] < 0).fillna(False)

    if int(require_asia_weak) == 1:
        asia_condition = asia_weak
    else:
        asia_condition = pd.Series(True, index=df.index)

    entries = is_entry_bar & is_business_day & asia_condition

    # Cierre incondicional en la hora de salida (sin importar nada más),
    # así nunca se arrastra posición a la siguiente sesión asiática.
    exits = is_exit_bar

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits