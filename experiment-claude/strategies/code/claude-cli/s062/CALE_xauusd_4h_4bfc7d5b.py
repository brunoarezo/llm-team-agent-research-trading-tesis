import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "m": (10, 60, "int"),
    "j": (1, 3, "int"),
    "hold": (2, 8, "int"),
    "s": (2, 10, "int"),
}


def indicators(df, m, j, hold, s):
    close = df["close"]
    low = df["low"]

    friday_sma = close.rolling(window=m, min_periods=m).mean()

    is_monday = pd.Series(df.index.dayofweek == 0, index=df.index)

    day_change = pd.Series(df.index.date, index=df.index)
    day_change = day_change.ne(day_change.shift(1))
    bar_no_in_day = day_change.astype(int).groupby(
        (df.index.date != pd.Series(df.index.date, index=df.index).shift(1).values)
    )

    dates = pd.Series(df.index.date, index=df.index)
    new_day = dates.ne(dates.shift(1)).astype(int)
    ordinal_in_day = new_day.copy()
    ordinal_in_day.iloc[0] = 0
    ordinal_in_day = (~new_day.astype(bool)).groupby(new_day.cumsum()).cumsum()

    recent_low = low.rolling(window=s, min_periods=s).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["friday_sma"] = friday_sma
    out["is_monday"] = is_monday
    out["ordinal_in_day"] = ordinal_in_day
    out["recent_low"] = recent_low
    return out


def generate_signals(df, m, j, hold, s):
    close = df["close"]
    low = df["low"]
    n = len(df)

    ind = indicators(df, m, j, hold, s)
    friday_sma = ind["friday_sma"]
    ordinal_in_day = ind["ordinal_in_day"]
    recent_low = ind["recent_low"]

    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_monday = dow == 0

    # cierre de viernes previo (ultima barra con dow==4 antes del bloque actual)
    is_friday = dow == 4
    friday_close = close.where(is_friday).ffill().shift(1)
    friday_sma_prev = friday_sma.where(is_friday).ffill().shift(1)

    strength_ok = friday_close > friday_sma_prev

    entry_slot = is_monday & (ordinal_in_day == j) & strength_ok

    entries = entry_slot.fillna(False).astype(bool).to_numpy()
    exits = np.zeros(n, dtype=bool)

    close_arr = close.to_numpy()
    recent_low_arr = recent_low.to_numpy()

    in_pos = False
    bars_in_pos = 0
    entry_week = None

    iso_week = pd.Series(df.index.isocalendar().week.values, index=df.index)
    iso_year = pd.Series(df.index.isocalendar().year.values, index=df.index)
    week_id = (iso_year.astype(str) + "-" + iso_week.astype(str)).to_numpy()

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            stop_hit = close_arr[i] < recent_low_arr[i] if not np.isnan(recent_low_arr[i]) else False
            same_week = week_id[i] == entry_week
            if bars_in_pos >= hold or stop_hit or not same_week:
                exits[i] = True
                in_pos = False
                bars_in_pos = 0
                entry_week = None
                continue

        if not in_pos and entries[i]:
            in_pos = True
            bars_in_pos = 0
            entry_week = week_id[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits