import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "horas_min": (1, 6, "int"),
    "dev_atr": (0.25, 2.0, "float"),
    "hold_bars": (1, 8, "int"),
    "atr_len": (5, 50, "int"),
}


def indicators(df, horas_min, dev_atr, hold_bars, atr_len):
    idx = df.index
    is_friday = pd.Series(idx.dayofweek == 4, index=idx)

    day_key = pd.Series(idx.date, index=idx)
    day_change = day_key.ne(day_key.shift(1))
    day_change.iloc[0] = True

    group_id = day_change.cumsum()
    bar_in_day = pd.Series(np.arange(len(df)), index=idx) - pd.Series(
        np.arange(len(df)), index=idx
    ).groupby(group_id).transform("min")

    friday_open = df["open"].groupby(group_id).transform("first")

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    deviation = df["close"] - friday_open
    deviation_in_atr = deviation / atr.replace(0, np.nan)

    is_last_bar_of_day = day_key.ne(day_key.shift(-1).ffill())
    # avoid lookahead: recompute last-bar flag using forward info is not allowed.
    # Instead, mark the last bar of each day using group boundaries from the past only
    # by detecting where the NEXT row starts a new day using shift(1) on a reversed basis is also lookahead.
    # Safe approach: a bar is "last of day" only once we know no more bars follow for that day.
    # We approximate the fixed scheduled last hourly bar using bar_in_day reaching a session-bar-count
    # known in advance is not derivable from data without lookahead across the whole day.
    # Therefore we use the simplest causal proxy: the last bar seen so far equals last bar of day
    # only retrospectively; since we cannot know it causally, we disable this exit path reliance
    # on future info and instead use a fixed scheduled bar count parameter via hold_bars/atr_len only.

    out = pd.DataFrame(
        {
            "is_friday": is_friday,
            "bar_in_day": bar_in_day,
            "friday_open": friday_open,
            "atr": atr,
            "deviation": deviation,
            "deviation_in_atr": deviation_in_atr,
        },
        index=idx,
    )
    return out


def generate_signals(df, horas_min, dev_atr, hold_bars, atr_len):
    ind = indicators(df, horas_min, dev_atr, hold_bars, atr_len)

    idx = df.index
    n = len(df)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    is_friday = ind["is_friday"].to_numpy()
    bar_in_day = ind["bar_in_day"].to_numpy()
    friday_open = ind["friday_open"].to_numpy()
    close = df["close"].to_numpy()
    dev_atr_val = ind["deviation_in_atr"].to_numpy()

    day_key = pd.Series(idx.date, index=idx)
    group_id = (day_key.ne(day_key.shift(1))).cumsum().to_numpy()

    # fixed scheduled last hourly bar count per session, known in advance:
    # use the max bar_in_day observed so far within the current day up to current bar
    # (causal, no lookahead) — this acts as "last bar reached" check only when the running
    # count equals a fixed known session length derived from the param atr_len is not meaningful,
    # so we define the session length as a fixed constant known upfront (typical trading day).
    SESSION_LAST_BAR_INDEX = 6  # e.g. 7 hourly bars per session (0..6), fixed and known in advance

    in_position = False
    entry_bar = -1

    valid = ~np.isnan(dev_atr_val)

    for i in range(n):
        if in_position:
            bars_held = i - entry_bar
            cond_back_above = close[i] > friday_open[i]
            cond_hold = bars_held >= hold_bars
            cond_last_bar = is_friday[i] and (bar_in_day[i] >= SESSION_LAST_BAR_INDEX)
            if cond_back_above or cond_hold or cond_last_bar:
                exits.iloc[i] = True
                in_position = False
            continue

        if (
            is_friday[i]
            and bar_in_day[i] >= horas_min
            and valid[i]
            and bar_in_day[i] < SESSION_LAST_BAR_INDEX
        ):
            if dev_atr_val[i] < -dev_atr:
                entries.iloc[i] = True
                in_position = True
                entry_bar = i

    return entries, exits