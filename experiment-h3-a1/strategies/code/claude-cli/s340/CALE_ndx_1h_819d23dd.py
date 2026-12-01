import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ancho": (1, 5, "int"),
    "ma_len": (10, 60, "int"),
    "hold_bars": (2, 12, "int"),
    "stop_buffer": (0.0, 2.0, "float"),
}


def _session_groups(df):
    dates = df.index.normalize()
    return dates


def indicators(df, ancho, ma_len, hold_bars, stop_buffer):
    close = df["close"]
    low = df["low"]

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    dates = _session_groups(df)
    day_of_month = df.index.day.to_numpy()

    is_new_day = np.empty(len(df), dtype=bool)
    is_new_day[0] = True
    if len(df) > 1:
        is_new_day[1:] = dates.to_numpy()[1:] != dates.to_numpy()[:-1]

    prev_day_close = pd.Series(np.where(is_new_day, np.nan, np.nan), index=df.index)
    prev_session_last_close = close.shift(1).where(pd.Series(is_new_day, index=df.index))
    prev_session_last_close = prev_session_last_close.ffill()

    prev_session_last_ma = ma.shift(1).where(pd.Series(is_new_day, index=df.index))
    prev_session_last_ma = prev_session_last_ma.ffill()

    prev_session_low = low.shift(1).where(pd.Series(is_new_day, index=df.index))
    prev_session_low = prev_session_low.ffill()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["day_of_month"] = day_of_month
    out["is_first_bar_of_day"] = is_new_day
    out["prev_session_last_close"] = prev_session_last_close
    out["prev_session_last_ma"] = prev_session_last_ma
    out["prev_session_low"] = prev_session_low
    out["cycle_window"] = ((day_of_month >= 1) & (day_of_month <= ancho)) | (
        (day_of_month >= 15) & (day_of_month <= 15 + ancho)
    )
    out["stop_level"] = prev_session_low * (1.0 - stop_buffer / 100.0)
    return out


def generate_signals(df, ancho, ma_len, hold_bars, stop_buffer):
    ind = indicators(df, ancho, ma_len, hold_bars, stop_buffer)

    trend_ok = ind["prev_session_last_close"] > ind["prev_session_last_ma"]

    raw_entry = (
        ind["is_first_bar_of_day"]
        & ind["cycle_window"]
        & trend_ok
        & ind["prev_session_last_close"].notna()
        & ind["prev_session_last_ma"].notna()
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_arr = raw_entry.to_numpy()
    stop_level_arr = ind["stop_level"].to_numpy()
    low_arr = df["low"].to_numpy()

    in_position = False
    bars_since_entry = 0
    current_stop = np.nan

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            hit_stop = low_arr[i] < current_stop if not math.isnan(current_stop) else False
            time_exit = bars_since_entry >= hold_bars
            if hit_stop or time_exit:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
                current_stop = np.nan
            continue

        if raw_entry_arr[i] and not math.isnan(stop_level_arr[i]):
            entries[i] = True
            in_position = True
            bars_since_entry = 0
            current_stop = stop_level_arr[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s