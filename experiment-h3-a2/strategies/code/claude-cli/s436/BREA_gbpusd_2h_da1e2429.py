import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_end_hour": (4, 10, "int"),
    "entry_cutoff_hour": (10, 18, "int"),
    "buffer_atr": (0.0, 0.6, "float"),
    "session_end_hour": (16, 23, "int"),
    "atr_bars": (10, 70, "int"),
}


def _atr(df, atr_bars):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_bars, min_periods=atr_bars).mean()
    return atr


def _night_range_high(df, range_end_hour):
    hour = df.index.hour
    is_night = hour < range_end_hour
    day_key = df.index.normalize()

    night_high_val = df["high"].where(is_night)
    grp = pd.Series(night_high_val.values, index=day_key)
    # expanding max within each day, using only night bars, no look-ahead
    running_max = grp.groupby(level=0).cummax()
    running_max.index = df.index

    # only valid (non-nan) once at least one night bar has occurred that day
    # forward within the day: once night ends, the last night value should
    # persist for the rest of the day. We achieve this via ffill per day.
    night_high_series = pd.Series(running_max.values, index=df.index)
    day_groups = night_high_series.groupby(day_key)
    night_high_filled = day_groups.ffill()

    return night_high_filled


def indicators(df, range_end_hour, entry_cutoff_hour, buffer_atr, session_end_hour, atr_bars):
    atr = _atr(df, atr_bars)
    night_high = _night_range_high(df, range_end_hour)
    breakout_level = night_high + buffer_atr * atr

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["night_range_high"] = night_high
    out["breakout_level"] = breakout_level
    out["close"] = df["close"]
    out["hour"] = hour
    return out


def generate_signals(df, range_end_hour, entry_cutoff_hour, buffer_atr, session_end_hour, atr_bars):
    ind = indicators(df, range_end_hour, entry_cutoff_hour, buffer_atr, session_end_hour, atr_bars)

    day_key = df.index.normalize()
    hour = ind["hour"]

    in_entry_window = (hour >= range_end_hour) & (hour < entry_cutoff_hour)
    breakout_cond = (ind["close"] > ind["breakout_level"]) & ind["breakout_level"].notna()

    raw_entry = in_entry_window & breakout_cond

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    day_codes = day_key.values
    unique_days = pd.unique(day_codes)

    raw_entry_arr = raw_entry.to_numpy()
    close_arr = df["close"].to_numpy()
    night_high_arr = ind["night_range_high"].to_numpy()
    hour_arr = hour.to_numpy()

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for day in unique_days:
        day_mask = day_codes == day
        idxs = np.nonzero(day_mask)[0]
        if idxs.size == 0:
            continue

        in_position = False
        entry_level_used = np.nan
        entered_any = False

        for i in idxs:
            h = hour_arr[i]

            if not in_position and raw_entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                entered_any = True
                entry_level_used = night_high_arr[i]
                continue

            if in_position:
                is_last_bar_before_session_end = h >= session_end_hour
                broke_back_below = (
                    not np.isnan(entry_level_used) and close_arr[i] < entry_level_used
                )

                if is_last_bar_before_session_end or broke_back_below:
                    exits_arr[i] = True
                    in_position = False

        if entered_any and in_position:
            last_idx = idxs[-1]
            exits_arr[last_idx] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits