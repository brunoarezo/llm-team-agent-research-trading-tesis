import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "prev_bars": (1, 6, "int"),
    "hold_bars": (2, 24, "int"),
    "take_pct": (0.1, 2.0, "float"),
    "day_group": (0, 2, "int"),
}


def _get_entry_days(day_group):
    groups = {
        0: [0, 1],   # lunes, martes
        1: [2, 3],   # miercoles, jueves
        2: [3, 4],   # jueves, viernes
    }
    return groups[int(round(day_group))]


def indicators(df, entry_hour, prev_bars, hold_bars, take_pct, day_group):
    prev_bars_i = int(round(prev_bars))
    entry_hour_i = int(round(entry_hour))
    entry_days = _get_entry_days(day_group)

    close = df["close"]
    ret1 = close.pct_change()

    prev_return = close.pct_change(prev_bars_i)

    hour = df.index.hour
    dow = df.index.dayofweek

    is_entry_hour = pd.Series(hour == entry_hour_i, index=df.index)
    is_entry_day = pd.Series(np.isin(dow, entry_days), index=df.index)
    weakness = prev_return < 0

    out = pd.DataFrame(index=df.index)
    out["ret1"] = ret1
    out["prev_return"] = prev_return
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["is_entry_day"] = is_entry_day.astype(float)
    out["weakness"] = weakness.astype(float)
    return out


def generate_signals(df, entry_hour, prev_bars, hold_bars, take_pct, day_group):
    prev_bars_i = int(round(prev_bars))
    hold_bars_i = int(round(hold_bars))
    entry_hour_i = int(round(entry_hour))
    entry_days = _get_entry_days(day_group)

    close = df["close"]
    prev_return = close.pct_change(prev_bars_i)

    hour = df.index.hour
    dow = df.index.dayofweek

    is_entry_hour = pd.Series(hour == entry_hour_i, index=df.index)
    is_entry_day = pd.Series(np.isin(dow, entry_days), index=df.index)
    weakness = prev_return < 0

    entries = (is_entry_day & is_entry_hour & weakness).fillna(False)
    entries = entries & prev_return.notna()

    n = len(df)
    entry_price = np.full(n, np.nan)
    exits = np.zeros(n, dtype=bool)

    entry_idx = np.where(entries.values)[0]
    close_vals = close.values

    for idx in entry_idx:
        exit_idx = min(idx + hold_bars_i, n - 1)
        target_hit = False
        for j in range(idx + 1, exit_idx + 1):
            cum_ret = (close_vals[j] / close_vals[idx]) - 1.0
            if cum_ret >= take_pct / 100.0:
                exits[j] = True
                target_hit = True
                break
        if not target_hit:
            exits[exit_idx] = True

    exits_series = pd.Series(exits, index=df.index)

    return entries, exits_series