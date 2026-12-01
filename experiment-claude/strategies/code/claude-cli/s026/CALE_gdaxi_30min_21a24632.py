import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "f": (0.05, 0.5, "float"),
    "target_frac": (0.3, 0.7, "float"),
    "entry_cutoff_hour": (11.0, 14.0, "float"),
    "exit_hour": (14.5, 17.5, "float"),
}


def _hour_of_day(index):
    return index.hour + index.minute / 60.0


def _opening_range(df):
    hour = _hour_of_day(df.index)
    day = df.index.normalize()

    or_mask = (hour >= 7.0) & (hour < 9.0)

    high_masked = df["high"].where(or_mask)
    low_masked = df["low"].where(or_mask)

    # cummax/cummin dentro de la ventana 07:00-09:00 (solo usa datos ya vistos)
    or_high_running = high_masked.groupby(day).cummax()
    or_low_running = low_masked.groupby(day).cummin()

    # a partir de las 09:00 se arrastra el ultimo valor conocido (rango ya cerrado)
    or_high = or_high_running.groupby(day).ffill()
    or_low = or_low_running.groupby(day).ffill()

    return or_high, or_low, day, hour


def indicators(df, f, target_frac, entry_cutoff_hour, exit_hour):
    or_high, or_low, day, hour = _opening_range(df)
    or_range = or_high - or_low

    sweep_level = or_low - f * or_range
    target_level = or_low + target_frac * or_range
    stop_buffer = (f / 2.0) * or_range

    out = pd.DataFrame(index=df.index)
    out["or_high"] = or_high
    out["or_low"] = or_low
    out["or_range"] = or_range
    out["sweep_level"] = sweep_level
    out["target_level"] = target_level
    out["stop_buffer"] = stop_buffer
    out["hour"] = hour
    return out


def generate_signals(df, f, target_frac, entry_cutoff_hour, exit_hour):
    ind = indicators(df, f, target_frac, entry_cutoff_hour, exit_hour)

    hour = ind["hour"]
    or_low = ind["or_low"]
    or_range = ind["or_range"]
    sweep_level = ind["sweep_level"]

    valid_or = or_range.notna() & (or_range > 0)

    entry_window = (hour >= 9.0) & (hour < entry_cutoff_hour)

    swept = df["low"] < sweep_level
    rejected = df["close"] > or_low

    raw_entry = (entry_window & valid_or & swept & rejected).fillna(False)

    day = df.index.normalize()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    lows = df["low"].to_numpy()
    highs = df["high"].to_numpy()
    hours = hour.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()
    or_low_vals = or_low.to_numpy()
    or_range_vals = or_range.to_numpy()
    day_vals = day.to_numpy()

    in_position = False
    current_stop = np.nan
    current_target = np.nan
    entered_today = False
    current_day = None

    n = len(df)
    for i in range(n):
        this_day = day_vals[i]
        if this_day != current_day:
            current_day = this_day
            entered_today = False

        if in_position:
            target_hit = highs[i] >= current_target
            stop_hit = lows[i] <= current_stop
            time_hit = hours[i] >= exit_hour
            if target_hit or stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                current_stop = np.nan
                current_target = np.nan
            continue

        if (not entered_today) and raw_entry_vals[i]:
            entries.iloc[i] = True
            entered_today = True
            in_position = True
            current_target = or_low_vals[i] + target_frac * or_range_vals[i]
            current_stop = lows[i] - (f / 2.0) * or_range_vals[i]

    return entries, exits