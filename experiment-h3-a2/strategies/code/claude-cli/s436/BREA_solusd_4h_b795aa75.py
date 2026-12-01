import numpy as np
import pandas as pd

PARAM_SPACE = {
    "window_bars": (2, 16, "int"),
    "buffer_atr": (0.0, 1.0, "float"),
    "stop_atr": (0.5, 4.0, "float"),
    "max_hold": (6, 40, "int"),
}


def indicators(df, window_bars, buffer_atr, stop_atr, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(24, min_periods=24).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    monday_of_week = pd.Series(
        df.index.normalize() - pd.to_timedelta(dow.values, unit="D"),
        index=df.index,
    )
    next_monday = monday_of_week + pd.Timedelta(days=7)

    is_weekend = dow.isin([5, 6])

    weekend_group = next_monday[is_weekend]
    wh_series = high[is_weekend].groupby(weekend_group).max()
    wl_series = low[is_weekend].groupby(weekend_group).min()

    wh = monday_of_week.map(wh_series)
    wl = monday_of_week.map(wl_series)

    bar_pos = dow.groupby(monday_of_week).cumcount()

    out = pd.DataFrame(
        {
            "atr": atr,
            "weekend_high": wh,
            "weekend_low": wl,
            "bar_pos_in_week": bar_pos,
            "week_label": monday_of_week,
        },
        index=df.index,
    )
    return out


def generate_signals(df, window_bars, buffer_atr, stop_atr, max_hold):
    ind = indicators(df, window_bars, buffer_atr, stop_atr, max_hold)
    atr = ind["atr"]
    wh = ind["weekend_high"]
    wl = ind["weekend_low"]
    bar_pos = ind["bar_pos_in_week"]
    week_label = ind["week_label"]
    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0
    max_close_since_entry = -np.inf
    entered_weeks = set()

    atr_vals = atr.values
    wh_vals = wh.values
    wl_vals = wl.values
    bar_pos_vals = bar_pos.values
    week_vals = week_label.values
    close_vals = close.values

    for i in range(n):
        c = close_vals[i]
        a = atr_vals[i]
        w = week_vals[i]
        bp = bar_pos_vals[i]
        h = wh_vals[i]
        l = wl_vals[i]

        if in_position:
            bars_since_entry += 1
            if c > max_close_since_entry:
                max_close_since_entry = c

            stop_trigger = (not np.isnan(a)) and (c < max_close_since_entry - stop_atr * a)
            wl_break = (not np.isnan(l)) and (c < l)
            hold_trigger = bars_since_entry >= max_hold

            if stop_trigger or wl_break or hold_trigger:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0
                max_close_since_entry = -np.inf
            continue

        if (
            w not in entered_weeks
            and bp < window_bars
            and not np.isnan(h)
            and not np.isnan(a)
        ):
            if c > h + buffer_atr * a:
                entries.iloc[i] = True
                in_position = True
                entered_weeks.add(w)
                bars_since_entry = 0
                max_close_since_entry = c

    return entries, exits