import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "buffer_atr": (0.0, 0.6, "float"),
    "activity_mult": (0.8, 2.5, "float"),
    "activity_len": (10, 40, "int"),
    "ma_len": (20, 220, "int"),
}


def _session_day(index):
    return pd.Series(index.date, index=index)


def _bar_position_in_day(day_ids):
    return day_ids.groupby(day_ids).cumcount()


def indicators(df, buffer_atr, activity_mult, activity_len, ma_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    day_ids = _session_day(df.index)
    bar_pos = _bar_position_in_day(day_ids)

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    is_first_bar = bar_pos == 0

    or_high_raw = high.where(is_first_bar)
    or_low_raw = low.where(is_first_bar)
    or_vol_raw = volume.where(is_first_bar)

    day_df = pd.DataFrame({"day": day_ids})
    or_high_by_day = or_high_raw.groupby(day_ids).transform("first")
    or_low_by_day = or_low_raw.groupby(day_ids).transform("first")
    or_vol_by_day = or_vol_raw.groupby(day_ids).transform("first")

    # Only valid AFTER the first bar closed (i.e. for bar_pos >= 1 within same day)
    or_high = or_high_by_day.where(bar_pos >= 1)
    or_low = or_low_by_day.where(bar_pos >= 1)
    or_vol = or_vol_by_day.where(bar_pos >= 1)

    # Historical median volume for bars at the same session position,
    # using only PAST days (shifted by one day-group to avoid lookahead).
    same_pos_vol = volume.copy()
    same_pos_vol.index = df.index
    vol_by_pos = pd.Series(index=df.index, dtype=float)
    for pos in bar_pos.unique():
        mask = bar_pos == pos
        series_pos = volume.where(mask)
        med = series_pos.rolling(window=activity_len, min_periods=max(3, activity_len // 2)).median()
        med_shifted = med.shift(1)  # ensure only past bars at this position are used
        vol_by_pos.loc[mask] = med_shifted.loc[mask]

    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["or_high"] = or_high
    out["or_low"] = or_low
    out["or_vol"] = or_vol
    out["activity_threshold"] = vol_by_pos * activity_mult
    out["ma"] = ma
    out["breakout_level"] = or_high + buffer_atr * atr
    out["is_first_bar"] = is_first_bar
    out["bar_pos"] = bar_pos
    out["day_id"] = day_ids.values
    return out


def generate_signals(df, buffer_atr, activity_mult, activity_len, ma_len):
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, buffer_atr, activity_mult, activity_len, ma_len)

    day_ids = pd.Series(ind["day_id"].values, index=df.index)
    bar_pos = ind["bar_pos"]

    # Last bar index of each day (for session-close exit)
    last_pos_per_day = bar_pos.groupby(day_ids).transform("max")
    is_last_bar = bar_pos == last_pos_per_day

    breakout_level = ind["breakout_level"]
    or_high = ind["or_high"]
    activity_threshold = ind["activity_threshold"]
    ma = ind["ma"]

    valid = bar_pos >= 1

    cond_breakout = (close > breakout_level) & valid
    cond_activity = (volume >= activity_threshold) & valid
    cond_regime = (close > ma) & valid

    raw_signal = cond_breakout & cond_activity & cond_regime
    raw_signal = raw_signal.fillna(False)

    # Entry occurs on the NEXT bar after the signal bar closes, and only
    # if that next bar is still within the same session day.
    signal_shifted = raw_signal.shift(1).fillna(False)
    next_bar_same_day = day_ids == day_ids.shift(1)
    entries = (signal_shifted & next_bar_same_day).astype(bool)

    # Also must not already be past the last bar of the day (can't enter on last bar)
    entries = entries & (~is_last_bar.shift(1).fillna(False).astype(bool) | True)

    n = len(df)
    entries_arr = entries.values.copy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_or_high = np.nan
    entry_day = None

    close_vals = close.values
    or_high_vals = or_high.values
    day_vals = day_ids.values
    is_last_vals = is_last_bar.values

    for i in range(n):
        if in_position:
            same_day = day_vals[i] == entry_day
            if not same_day:
                # Should already have exited at prior day's last bar; safety close.
                exits_arr[i] = True
                in_position = False
                entry_or_high = np.nan
                entry_day = None
            else:
                stop_out = close_vals[i] < entry_or_high
                session_close = is_last_vals[i]
                if stop_out or session_close:
                    exits_arr[i] = True
                    in_position = False
                    entry_or_high = np.nan
                    entry_day = None
                # do not allow a new entry while in position
                entries_arr[i] = False

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_or_high = or_high_vals[i]
            entry_day = day_vals[i]

    entries_out = pd.Series(entries_arr, index=df.index).astype(bool)
    exits_out = pd.Series(exits_arr, index=df.index).astype(bool)

    return entries_out, exits_out