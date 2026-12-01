import pandas as pd
import numpy as np

PARAM_SPACE = {
    "week_bars": (20, 50, "int"),
    "vol_mult": (1.2, 3.0, "float"),
    "long_lookback": (60, 300, "int"),
    "entry_hour": (14, 17, "int"),
    "exit_hour": (7, 11, "int"),
}


def indicators(df, week_bars, vol_mult, long_lookback, entry_hour, exit_hour):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    week_return = close.shift(1) / close.shift(1 + week_bars) - 1.0

    bar_range = (high - low)
    avg_range_week = bar_range.shift(1).rolling(window=week_bars, min_periods=week_bars).mean()
    median_range_long = bar_range.shift(1).rolling(window=long_lookback, min_periods=long_lookback).median()
    range_ratio = avg_range_week / median_range_long

    dow = df.index.dayofweek
    hour = df.index.hour

    is_friday = pd.Series(dow == 4, index=df.index)
    is_monday = pd.Series(dow == 0, index=df.index)

    hour_series = pd.Series(hour, index=df.index)

    friday_hours = hour_series.where(is_friday)
    last_friday_hour = friday_hours.groupby(df.index.normalize()).transform("max")
    is_entry_bar = is_friday & (hour_series >= entry_hour) & (hour_series == last_friday_hour)

    monday_hours = hour_series.where(is_monday)
    first_monday_hour = monday_hours.groupby(df.index.normalize()).transform("min")
    is_exit_bar = is_monday & (hour_series <= exit_hour) & (hour_series == first_monday_hour)

    out = pd.DataFrame(index=df.index)
    out["week_return"] = week_return
    out["avg_range_week"] = avg_range_week
    out["median_range_long"] = median_range_long
    out["range_ratio"] = range_ratio
    out["is_entry_bar"] = is_entry_bar.astype(float)
    out["is_exit_bar"] = is_exit_bar.astype(float)
    return out


def generate_signals(df, week_bars, vol_mult, long_lookback, entry_hour, exit_hour):
    ind = indicators(df, week_bars, vol_mult, long_lookback, entry_hour, exit_hour)

    week_return = ind["week_return"]
    range_ratio = ind["range_ratio"]
    is_entry_bar = ind["is_entry_bar"] > 0.5
    is_exit_bar = ind["is_exit_bar"] > 0.5

    valid = week_return.notna() & range_ratio.notna()

    entries_raw = (
        is_entry_bar
        & valid
        & (week_return > 0.0)
        & (range_ratio <= vol_mult)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    for i in range(n):
        if not in_position:
            if entries_raw.iloc[i]:
                entries.iloc[i] = True
                in_position = True
        else:
            if is_exit_bar.iloc[i]:
                exits.iloc[i] = True
                in_position = False

    return entries, exits