import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "m_momentum": (3, 12, "int"),
    "n_range": (10, 60, "int"),
    "quartil": (0.15, 0.45, "float"),
    "hold_bars": (2, 10, "int"),
    "hora_barra": (0, 1, "int"),
}


def _weekday_hour_masks(df):
    idx = df.index
    weekday = pd.Series(idx.weekday, index=idx)
    is_thursday = weekday == 3
    is_friday = weekday == 4
    return is_thursday, is_friday


def _last_bar_of_day_mask(df, day_mask):
    idx = df.index
    day = pd.Series(idx.date, index=idx)
    day_masked = day.where(day_mask, other=pd.NaT)
    next_day = day_masked.shift(-1)
    is_last = day_mask & (day_masked != next_day)
    is_last = is_last.fillna(False)
    return is_last


def indicators(df, m_momentum, n_range, quartil, hold_bars, hora_barra):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret_m = close.pct_change(m_momentum)

    roll_high = high.rolling(n_range).max()
    roll_low = low.rolling(n_range).min()
    rng = roll_high - roll_low
    rng_safe = rng.replace(0, np.nan)
    close_pos_in_range = (close - roll_low) / rng_safe

    roll_high_m = high.rolling(m_momentum).max()

    out = pd.DataFrame(index=df.index)
    out["ret_m"] = ret_m
    out["roll_high_n"] = roll_high
    out["roll_low_n"] = roll_low
    out["close_pos_in_range"] = close_pos_in_range
    out["roll_high_m"] = roll_high_m
    return out


def generate_signals(df, m_momentum, n_range, quartil, hold_bars, hora_barra):
    ind = indicators(df, m_momentum, n_range, quartil, hold_bars, hora_barra)

    is_thursday, is_friday = _weekday_hour_masks(df)
    is_last_thursday = _last_bar_of_day_mask(df, is_thursday)
    is_last_friday = _last_bar_of_day_mask(df, is_friday)

    day_mask = is_last_friday if hora_barra == 1 else is_last_thursday

    momentum_negativo = ind["ret_m"] < 0
    cierre_extremo_bajo = ind["close_pos_in_range"] <= quartil

    entries = day_mask & momentum_negativo & cierre_extremo_bajo
    entries = entries.fillna(False)

    n = len(df)
    exit_flags = np.zeros(n, dtype=bool)
    entry_idx = np.flatnonzero(entries.to_numpy())

    close_vals = df["close"].to_numpy()
    roll_high_m_vals = ind["roll_high_m"].to_numpy()

    for i in entry_idx:
        target_time_exit = min(i + hold_bars, n - 1)
        breakout_level = roll_high_m_vals[i]
        exit_pos = target_time_exit
        if not math.isnan(breakout_level):
            j_end = min(i + hold_bars, n - 1)
            for j in range(i + 1, j_end + 1):
                if close_vals[j] > breakout_level:
                    exit_pos = j
                    break
        exit_flags[exit_pos] = True

    exits = pd.Series(exit_flags, index=df.index)

    return entries, exits