import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_anchor": (60, 220, "int"),
    "k_pos": (0.65, 0.95, "float"),
    "m_trail": (4, 16, "int"),
    "hold_mult": (3, 9, "int"),
}


def _eligible_mask(df):
    # Barras de sesion "contado abierto": hora de broker 16 a 22.
    # Excluye premercado (hora 15) y cualquier barra de hora 0.
    hour = df.index.hour
    return (hour >= 16) & (hour <= 22)


def _rolling_prior_sessions_high(df, n_sessions):
    # Maximo de los high de las n_sessions sesiones COMPLETAS anteriores
    # (nunca incluye la sesion en curso: shift(1) sobre la serie diaria).
    day_key = df.index.normalize()
    daily_high = df["high"].groupby(day_key).max().sort_index()
    roll = daily_high.rolling(n_sessions, min_periods=n_sessions).max().shift(1)
    mapped = roll.reindex(day_key)
    mapped.index = df.index
    return mapped


def indicators(df, w_anchor, k_pos, m_trail, hold_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    hour = pd.Series(df.index.hour, index=df.index)

    elig = pd.Series(_eligible_mask(df), index=df.index)

    rng = (high - low)
    pos_in_range = (close - low) / rng.replace(0.0, np.nan)

    # Media de anclaje: promedio de los w_anchor cierres ELEGIBLES (hora 16-22)
    # anteriores a la barra actual (excluye el cierre actual).
    close_elig = close[elig]
    anchor_mean_elig = close_elig.rolling(w_anchor, min_periods=w_anchor).mean().shift(1)
    anchor_mean = anchor_mean_elig.reindex(df.index)

    # Minimo de los low de las m_trail barras ELEGIBLES anteriores (para el stop).
    low_elig = low[elig]
    min_low_trail_elig = low_elig.rolling(m_trail, min_periods=m_trail).min().shift(1)
    min_low_trail = min_low_trail_elig.reindex(df.index)

    # Maximo de los high de las 10 sesiones completas anteriores (constante, no parametro).
    roll_max_10sessions = _rolling_prior_sessions_high(df, 10)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["eligible"] = elig
    out["pos_in_range"] = pos_in_range
    out["anchor_mean"] = anchor_mean
    out["min_low_trail"] = min_low_trail
    out["roll_max_10sessions"] = roll_max_10sessions
    return out


def generate_signals(df, w_anchor, k_pos, m_trail, hold_mult):
    ind = indicators(df, w_anchor, k_pos, m_trail, hold_mult)

    close = df["close"].values
    hour = ind["hour"].values
    elig = ind["eligible"].values
    pos_in_range = ind["pos_in_range"].values
    anchor_mean = ind["anchor_mean"].values
    min_low_trail = ind["min_low_trail"].values
    roll_max_10sessions = ind["roll_max_10sessions"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    cond_a = np.where(np.isnan(pos_in_range), False, pos_in_range >= k_pos)
    cond_b = np.where(np.isnan(anchor_mean), False, close > anchor_mean)
    cond_c = np.where(
        np.isnan(roll_max_10sessions), False, close <= roll_max_10sessions
    )
    entry_hour_ok = (hour == 21) | (hour == 22)
    entry_candidate = entry_hour_ok & cond_a & cond_b & cond_c

    in_position = False
    bars_held = 0
    min_hold_bars = hold_mult * m_trail

    for i in range(n):
        if not in_position:
            if entry_candidate[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            if elig[i]:
                bars_held += 1
                trail_hit = (not np.isnan(min_low_trail[i])) and (
                    close[i] < min_low_trail[i]
                )
                time_hit = bars_held >= min_hold_bars
                if trail_hit or time_hit:
                    exits[i] = True
                    in_position = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s