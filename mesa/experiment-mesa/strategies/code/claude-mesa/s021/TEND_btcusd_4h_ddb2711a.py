import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (3, 5, "int"),
    "a": (0.6, 2.1, "float"),
    "hold_mult": (3, 9, "int"),
}


def _atr(df, period=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period, min_periods=period).mean()
    return atr


def indicators(df, k, a, hold_mult):
    close = df["close"]
    atr = _atr(df, 14)

    # racha de cierres estrictamente ascendentes uno a uno
    up = (close > close.shift(1)).astype(float)
    # racha actual: cuantos "up" consecutivos terminan en t
    streak = up.groupby((up != up.shift(1)).cumsum()).cumcount() + 1
    streak = streak.where(up == 1, 0.0)

    # desplazamiento acumulado close(t) - close(t-k), usando ATR calculado hasta t-k
    disp = close - close.shift(k)
    atr_ref = atr.shift(k)
    disp_norm = disp / atr_ref

    # condicion C(t): escalera de largo >= k Y desplazamiento >= a*ATR
    ladder_ok = streak >= k
    disp_ok = disp >= (a * atr_ref)
    condition = ladder_ok & disp_ok

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["streak"] = streak
    out["disp"] = disp
    out["atr_ref"] = atr_ref
    out["disp_norm"] = disp_norm
    out["condition"] = condition.astype(float)
    return out


def generate_signals(df, k, a, hold_mult):
    close = df["close"]
    ind = indicators(df, k, a, hold_mult)
    condition = ind["condition"].astype(bool)

    # cruce: condicion falsa en t-1, verdadera en t -> entrada en el cierre de t
    cond_prev = condition.shift(1).fillna(False)
    cross = condition & (~cond_prev)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    atr_arr = ind["atr"].to_numpy()
    close_arr = close.to_numpy()
    cross_arr = cross.to_numpy()

    # hora de broker: evitar abrir en 00:00, diferir al cierre de la siguiente barra operable
    try:
        hours = df.index.hour
    except AttributeError:
        hours = np.full(n, -1)

    hold_bars = int(round(hold_mult * k))
    if hold_bars < 1:
        hold_bars = 1

    in_position = False
    entry_idx = -1
    P0 = np.nan
    A0 = np.nan

    i = 0
    pending_entry = False

    while i < n:
        if not in_position:
            trigger = cross_arr[i] or pending_entry
            if trigger:
                if hours[i] == 0:
                    # diferir al cierre de la siguiente barra operable
                    pending_entry = True
                else:
                    entries.iloc[i] = True
                    in_position = True
                    entry_idx = i
                    P0 = close_arr[i]
                    A0 = atr_arr[i]
                    pending_entry = False
        else:
            bars_held = i - entry_idx
            stop_hit = (not np.isnan(A0)) and (close_arr[i] <= P0 - 2.5 * A0)
            time_hit = bars_held >= hold_bars
            exit_condition = stop_hit or time_hit
            if exit_condition:
                if hours[i] == 0:
                    # diferir salida al cierre de la siguiente barra operable
                    j = i + 1
                    while j < n and hours[j] == 0:
                        j += 1
                    if j < n:
                        exits.iloc[j] = True
                    else:
                        exits.iloc[i] = True
                    in_position = False
                    entry_idx = -1
                    P0 = np.nan
                    A0 = np.nan
                else:
                    exits.iloc[i] = True
                    in_position = False
                    entry_idx = -1
                    P0 = np.nan
                    A0 = np.nan
        i += 1

    return entries, exits