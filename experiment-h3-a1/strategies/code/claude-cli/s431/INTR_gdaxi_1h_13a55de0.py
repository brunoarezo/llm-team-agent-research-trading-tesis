import pandas as pd
import numpy as np

PARAM_SPACE = {
    "us_open_hour": (10, 18, "int"),
    "morning_drop": (0.1, 1.5, "float"),
    "atr_lookback": (10, 120, "int"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, us_open_hour, morning_drop, atr_lookback, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_lookback, min_periods=atr_lookback).mean()

    day = df.index.normalize()
    day_codes = day.values.astype("int64")
    is_new_day = np.empty(len(df), dtype=bool)
    is_new_day[0] = True
    is_new_day[1:] = day_codes[1:] != day_codes[:-1]

    day_group = pd.Series(np.cumsum(is_new_day), index=df.index)

    first_open_of_day = df["open"].groupby(day_group).transform("first")

    morning_return = (close - first_open_of_day) / atr.replace(0, np.nan)

    hour = df.index.hour
    is_us_open_bar = pd.Series(hour == us_open_hour, index=df.index)

    out = pd.DataFrame(
        {
            "atr": atr,
            "morning_return_norm": morning_return,
            "is_us_open_bar": is_us_open_bar,
            "day_group": day_group,
        },
        index=df.index,
    )
    return out


def generate_signals(df, us_open_hour, morning_drop, atr_lookback, hold_bars):
    ind = indicators(df, us_open_hour, morning_drop, atr_lookback, hold_bars)

    morning_return_norm = ind["morning_return_norm"]
    is_us_open_bar = ind["is_us_open_bar"]
    day_group = ind["day_group"]

    valid = morning_return_norm.notna()

    entries = is_us_open_bar & valid & (morning_return_norm < -morning_drop)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    day_group_vals = day_group.values
    entry_positions = np.flatnonzero(entries.values)

    for pos in entry_positions:
        current_day = day_group_vals[pos]
        target_pos = pos + hold_bars

        # find end of current european session (last bar with same day_group)
        day_end_pos = pos
        j = pos
        while j < n and day_group_vals[j] == current_day:
            day_end_pos = j
            j += 1

        exit_pos = min(target_pos, day_end_pos)
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    entries = entries & ~exits

    return entries, exits