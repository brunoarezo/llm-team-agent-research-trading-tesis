import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),
    "hold_bars": (1, 12, "int"),
    "crash_thr": (0.01, 0.08, "float"),
}


def _weekly_context(df):
    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)
    date = pd.Series(df.index.date, index=df.index)

    prev_date = date.shift(1)
    is_first_bar_of_day = date.ne(prev_date)
    if len(is_first_bar_of_day) > 0:
        is_first_bar_of_day.iloc[0] = True

    friday_hours = hour[dow == 4]
    if len(friday_hours) > 0:
        last_hour_fri = int(friday_hours.max())
    else:
        last_hour_fri = int(hour.max()) if len(hour) > 0 else 0
    is_last_bar_of_week = (dow == 4) & (hour == last_hour_fri)

    week_period = df.index.to_period("W-FRI")
    weekly_close = df["close"].groupby(week_period).last().sort_index()
    weekly_ret = weekly_close.pct_change()
    prev_week_period = week_period - 1
    ret_prev_week = pd.Series(
        weekly_ret.reindex(prev_week_period).to_numpy(), index=df.index
    )

    return dow, hour, is_first_bar_of_day, is_last_bar_of_week, ret_prev_week


def indicators(df, entry_dow, hold_bars, crash_thr):
    dow, hour, is_first_bar_of_day, is_last_bar_of_week, ret_prev_week = _weekly_context(df)

    entry_day_match = (dow == entry_dow) & is_first_bar_of_day
    crash_filter_pass = ret_prev_week >= -crash_thr

    out = pd.DataFrame(
        {
            "dow": dow.astype(float),
            "hour": hour.astype(float),
            "is_first_bar_of_day": is_first_bar_of_day.astype(float),
            "is_last_bar_of_week": is_last_bar_of_week.astype(float),
            "ret_prev_week": ret_prev_week,
            "entry_day_match": entry_day_match.astype(float),
            "crash_filter_pass": crash_filter_pass.astype(float),
            "hold_bars_param": pd.Series(float(hold_bars), index=df.index),
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_dow, hold_bars, crash_thr):
    dow, hour, is_first_bar_of_day, is_last_bar_of_week, ret_prev_week = _weekly_context(df)

    dow_v = dow.to_numpy()
    is_first_v = is_first_bar_of_day.to_numpy()
    is_last_week_v = is_last_bar_of_week.to_numpy()
    ret_prev_v = ret_prev_week.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if bars_in_trade >= hold_bars or is_last_week_v[i]:
                exits[i] = True
                in_position = False

        if not in_position and not exits[i]:
            if is_first_v[i] and dow_v[i] == entry_dow:
                prev_ret = ret_prev_v[i]
                if not np.isnan(prev_ret) and prev_ret >= -crash_thr:
                    entries[i] = True
                    in_position = True
                    bars_in_trade = 0
                    if is_last_week_v[i]:
                        exits[i] = True
                        in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits