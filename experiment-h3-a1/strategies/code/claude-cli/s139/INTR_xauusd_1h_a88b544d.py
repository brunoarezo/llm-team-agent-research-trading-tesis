import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (12, 20, "int"),   # hora (0-23) a partir de la cual se busca la barra de entrada del viernes
    "atr_n": (5, 30, "int"),           # periodo del ATR
    "max_impulso": (0.2, 3.0, "float"),# impulso alcista máximo permitido (en unidades de ATR) para entrar
    "hold_bars": (1, 20, "int"),       # nº de barra de la sesión del lunes en la que se cierra por tiempo
    "stop_atr": (0.5, 5.0, "float"),   # distancia del stop de protección, en múltiplos de ATR
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, hora_entrada, atr_n, max_impulso, hold_bars, stop_atr):
    atr = _atr(df, atr_n)

    # apertura de la sesión (primer 'open' del día, usando solo barras ya vistas
    # de ese mismo día: no hay adelanto de información porque el valor no
    # depende de barras futuras, solo de la posición cronológica del grupo)
    day_key = df.index.normalize()
    session_open = df.groupby(day_key)["open"].transform("first")

    impulso = (df["close"] - session_open) / atr

    hour = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)  # viernes = 4

    week_start = df.index.normalize() - pd.to_timedelta(df.index.dayofweek, unit="D")
    pos_in_week = df.groupby(week_start).cumcount()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["session_open"] = session_open
    out["impulso"] = impulso
    out["hour"] = hour
    out["dow"] = dow
    out["pos_in_week"] = pos_in_week
    return out


def generate_signals(df, hora_entrada, atr_n, max_impulso, hold_bars, stop_atr):
    ind = indicators(df, hora_entrada, atr_n, max_impulso, hold_bars, stop_atr)
    atr = ind["atr"]
    impulso = ind["impulso"]

    n = len(df)
    idx = df.index

    week_start = idx.normalize() - pd.to_timedelta(idx.dayofweek, unit="D")

    # barra candidata: PRIMERA barra del viernes con hora >= hora_entrada de cada
    # semana. Al mover hora_entrada cambia la barra concreta que dispara la
    # entrada (y por tanto su precio, su ATR y su impulso), no solo un filtro
    # cosmético.
    friday_after_mask = (ind["dow"] == 4) & (ind["hour"] >= hora_entrada)
    cum_in_week = friday_after_mask.groupby(week_start).cumsum()
    entry_candidate = friday_after_mask & (cum_in_week == 1)

    valid = atr.notna() & impulso.notna()
    entry_signal = entry_candidate & valid & (impulso < max_impulso)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    week_start_arr = week_start.values
    close_arr = df["close"].to_numpy()
    low_arr = df["low"].to_numpy()
    atr_arr = atr.to_numpy()

    entry_positions = np.flatnonzero(entry_signal.to_numpy())

    occupied_until = -1
    seven_days = np.timedelta64(7, "D")

    for i in entry_positions:
        if i <= occupied_until:
            continue  # evita solapar operaciones si dos señales cayeran demasiado cerca

        entries.iloc[i] = True

        entry_price = close_arr[i]
        stop_level = entry_price - stop_atr * atr_arr[i]

        target_week = week_start_arr[i] + seven_days

        first_target_idx = int(np.searchsorted(week_start_arr, target_week, side="left"))
        last_target_idx = int(np.searchsorted(week_start_arr, target_week, side="right")) - 1

        if first_target_idx >= n or week_start_arr[first_target_idx] != target_week:
            # no hay datos de la semana siguiente en la muestra (fin de la serie):
            # no se genera señal de salida para esta entrada
            continue

        exit_time_idx = min(first_target_idx + hold_bars - 1, last_target_idx)

        scan_start = i + 1
        scan_end = exit_time_idx + 1
        stop_hits = np.flatnonzero(low_arr[scan_start:scan_end] < stop_level)

        if stop_hits.size > 0:
            exit_idx = scan_start + int(stop_hits[0])
        else:
            exit_idx = exit_time_idx

        exits.iloc[exit_idx] = True
        occupied_until = exit_idx

    return entries, exits