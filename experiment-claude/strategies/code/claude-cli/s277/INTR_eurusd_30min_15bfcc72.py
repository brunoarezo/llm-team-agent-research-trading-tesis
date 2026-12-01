import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lead_n": (2, 8, "int"),
    "pre_hours": (0.5, 3.0, "float"),
    "vol_lookback": (10, 40, "int"),
    "hold_bars": (1, 4, "int"),
    "fix_hour": (15, 17, "int"),
}


def _minutes_to_fix(index, fix_hour):
    # Minutos desde la hora del fix (0..1439), calculado sin mirar al futuro.
    minutes_of_day = index.hour * 60 + index.minute
    fix_minutes = fix_hour * 60
    return minutes_of_day - fix_minutes


def indicators(df, lead_n, pre_hours, vol_lookback, hold_bars, fix_hour):
    idx = df.index

    # Retorno acumulado de las ultimas lead_n barras de 30min, todas cerradas
    # (shift(1) para no incluir la barra actual, que aun no ha cerrado).
    cum_ret = (df["close"].shift(1) / df["close"].shift(1 + lead_n)) - 1.0

    # Volumen de tics de la barra actual (ya cerrada al momento de evaluar
    # la senal, pues usamos el volumen contemporaneo de la barra de entrada).
    vol_median = df["volume"].rolling(vol_lookback, min_periods=vol_lookback).median()
    vol_ratio = df["volume"] / vol_median

    # Distancia en minutos hasta la hora del fix, para localizar la barra
    # pre-fix objetivo.
    minutes_to_fix = pd.Series(_minutes_to_fix(idx, fix_hour), index=idx)

    # Ventana pre-fix objetivo en minutos.
    pre_window_minutes = pre_hours * 60.0

    out = pd.DataFrame(index=idx)
    out["cum_ret"] = cum_ret
    out["vol_ratio"] = vol_ratio
    out["minutes_to_fix"] = minutes_to_fix
    out["pre_window_minutes"] = pre_window_minutes
    out["dow"] = idx.dayofweek
    return out


def generate_signals(df, lead_n, pre_hours, vol_lookback, hold_bars, fix_hour):
    idx = df.index
    ind = indicators(df, lead_n, pre_hours, vol_lookback, hold_bars, fix_hour)

    bar_minutes = 30.0
    pre_window_minutes = ind["pre_window_minutes"]

    # Barra pre-fix objetivo: la que abre entre pre_hours y pre_hours-30min
    # antes del fix (es decir, la mas cercana al inicio de la ventana,
    # sin pasarse de ella), usando solo la marca temporal de la barra actual.
    is_target_bar = (ind["minutes_to_fix"] < 0) & (
        ind["minutes_to_fix"] >= -(pre_window_minutes)
    ) & (
        ind["minutes_to_fix"] < -(pre_window_minutes - bar_minutes)
    )

    # Dias de mitad de semana: martes(1), miercoles(2), jueves(3).
    is_midweek = ind["dow"].isin([1, 2, 3])

    cond_negative_drift = ind["cum_ret"] < 0.0
    cond_volume = ind["vol_ratio"] > 1.0

    entries = (
        is_target_bar
        & is_midweek
        & cond_negative_drift
        & cond_volume
    ).fillna(False)

    # Salida: hold fijo de hold_bars barras desde la entrada (aprox. la barra
    # que contiene o sigue inmediatamente al fix).
    entry_positions = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=idx)
    n = len(idx)
    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exits.iloc[exit_pos] = True
        else:
            exits.iloc[n - 1] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits