import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "z": (0.3, 2.5, "float"),
    "w": (8, 96, "int"),
    "g": (1.0, 6.0, "float"),
}

_ATR_PERIOD = 96
_HOLD_MAX = 48
_REFRACTORY = 192
_HOUR_MIN = 10
_HOUR_MAX = 22


def _atr(df, period):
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


def indicators(df, z, w, g):
    w = int(round(w))
    close = df["close"]

    atr96 = _atr(df, _ATR_PERIOD)
    atrp = atr96 / close

    ret_w = close / close.shift(w) - 1.0
    denom = atrp * math.sqrt(w)
    m = ret_w / denom.replace(0.0, np.nan)

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "atr96": atr96,
            "atrp": atrp,
            "ret_w": ret_w,
            "m": m,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, z, w, g):
    ind = indicators(df, z, w, g)
    m = ind["m"]
    hour = ind["hour"]
    atr96 = ind["atr96"]
    close = df["close"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    m_vals = m.to_numpy()
    hour_vals = hour.to_numpy()
    atr_vals = atr96.to_numpy()
    close_vals = close.to_numpy()

    m_prev = np.roll(m_vals, 1)
    m_prev[0] = np.nan

    cross_up = (m_vals > z) & (m_prev <= z)
    in_window = (hour_vals >= _HOUR_MIN) & (hour_vals <= _HOUR_MAX)
    not_midnight = hour_vals != 0
    valid_data = ~np.isnan(m_vals) & ~np.isnan(m_prev) & ~np.isnan(atr_vals)

    candidate = cross_up & in_window & not_midnight & valid_data

    in_position = False
    entry_idx = -1
    running_max_close = -np.inf
    last_entry_idx = -_REFRACTORY - 1

    i = 0
    while i < n:
        if in_position:
            running_max_close = max(running_max_close, close_vals[i])
            bars_held = i - entry_idx
            atr_now = atr_vals[i]

            drawdown_exit = (
                not np.isnan(atr_now)
                and (running_max_close - close_vals[i]) >= g * atr_now
            )
            time_exit = bars_held >= _HOLD_MAX

            if drawdown_exit or time_exit:
                exit_i = i
                if hour_vals[exit_i] == 0 and exit_i + 1 < n:
                    exit_i = exit_i + 1
                if exit_i < n:
                    exits[exit_i] = True
                in_position = False
                entry_idx = -1
                running_max_close = -np.inf
                if exit_i > i:
                    i = exit_i
        else:
            if candidate[i] and (i - last_entry_idx) > _REFRACTORY:
                entries[i] = True
                in_position = True
                entry_idx = i
                running_max_close = close_vals[i]
                last_entry_idx = i
        i += 1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits