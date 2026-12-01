import pandas as pd
import numpy as np


PARAM_SPACE = {
    "entry_hour": (13, 23, "int"),
    "hold_bars": (1, 6, "int"),
    "max_bars": (5, 40, "int"),
    "return_threshold": (0.0, 0.01, "float"),
    "min_range_frac": (0.0, 0.01, "float"),
}


def _weekly_context(df):
    dow = pd.Series(df.index.dayofweek, index=df.index)  # Lunes=0 ... Domingo=6
    hour = pd.Series(df.index.hour, index=df.index)
    day_key = df.index.normalize()

    is_thursday = dow == 3
    is_friday = dow == 4
    is_monday = dow == 0

    thu_close = df["close"].where(is_thursday)
    last_thu_close = thu_close.ffill()
    friday_return = df["close"] / last_thu_close - 1.0

    day_high_cum = df.groupby(day_key)["high"].cummax()
    day_low_cum = df.groupby(day_key)["low"].cummin()
    day_range_frac = (day_high_cum - day_low_cum) / df["close"]

    day_bar_count = df.groupby(day_key).cumcount() + 1

    return dow, hour, is_friday, is_monday, friday_return, day_range_frac, day_bar_count


def indicators(df, entry_hour, hold_bars, max_bars, return_threshold, min_range_frac):
    dow, hour, is_friday, is_monday, friday_return, day_range_frac, day_bar_count = _weekly_context(df)

    out = pd.DataFrame(index=df.index)
    out["friday_session_return"] = friday_return.where(is_friday)
    out["friday_session_range_frac"] = day_range_frac.where(is_friday)
    out["monday_bar_count"] = day_bar_count.where(is_monday).astype(float)
    out["is_friday_entry_hour"] = (is_friday & (hour == entry_hour)).astype(float)
    out["return_vs_threshold_gap"] = friday_return - (-return_threshold)
    out["range_vs_min_gap"] = day_range_frac - min_range_frac
    out["monday_vs_hold_gap"] = day_bar_count.astype(float) - hold_bars
    out["max_bars_ref"] = float(max_bars)

    return out


def generate_signals(df, entry_hour, hold_bars, max_bars, return_threshold, min_range_frac):
    dow, hour, is_friday, is_monday, friday_return, day_range_frac, day_bar_count = _weekly_context(df)

    at_entry_hour = is_friday & (hour == entry_hour)
    entries = (
        at_entry_hour
        & (friday_return < -return_threshold)
        & (day_range_frac >= min_range_frac)
    )
    entries = entries.fillna(False).astype(bool)

    monday_hold_exit = is_monday & (day_bar_count == hold_bars)
    monday_hold_exit = monday_hold_exit.fillna(False).astype(bool)

    n = len(df)
    pos = np.arange(n)
    entry_pos = pd.Series(np.where(entries.values, pos, np.nan), index=df.index).ffill()
    bars_since_entry = pos - entry_pos.values
    forced_exit = pd.Series(bars_since_entry == max_bars, index=df.index)
    forced_exit = forced_exit.fillna(False).astype(bool)

    exits = (monday_hold_exit | forced_exit).fillna(False).astype(bool)

    return entries, exits