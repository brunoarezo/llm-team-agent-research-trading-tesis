import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (8, 20, "int"),
    "ret_max": (0.0, 0.08, "float"),
    "hold_bars": (1, 6, "int"),
}


def _weekly_context(df):
    idx = df.index
    iso = idx.isocalendar()
    week_key = iso.year.astype(np.int64) * 100 + iso.week.astype(np.int64)
    week_key = pd.Series(week_key.values, index=idx)

    weekly_last_close = df["close"].groupby(week_key).transform("last")
    week_last_lookup = pd.Series(
        df["close"].values, index=week_key.values
    ).groupby(level=0).last().sort_index()
    prev_week_close_by_key = week_last_lookup.shift(1)
    prev_week_close = week_key.map(prev_week_close_by_key)
    prev_week_close.index = idx

    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    last_hour_seen = int(idx.hour.max())
    is_last_bar_of_week = (dow == 4) & (hour == last_hour_seen)

    weekly_return = df["close"] / prev_week_close - 1.0

    return dow, hour, prev_week_close, weekly_return, is_last_bar_of_week


def indicators(df, hora_entrada, ret_max, hold_bars):
    dow, hour, prev_week_close, weekly_return, is_last_bar_of_week = _weekly_context(df)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["hour"] = hour
    out["prev_week_close"] = prev_week_close
    out["weekly_return"] = weekly_return
    out["is_friday"] = (dow == 4).astype(int)
    out["is_last_bar_of_week"] = is_last_bar_of_week.astype(int)
    return out


def generate_signals(df, hora_entrada, ret_max, hold_bars):
    dow, hour, prev_week_close, weekly_return, is_last_bar_of_week = _weekly_context(df)

    entries = (
        (dow == 4)
        & (hour >= hora_entrada)
        & prev_week_close.notna()
        & (weekly_return < ret_max)
    ).fillna(False)

    n = len(df)
    idx_num = np.arange(n)
    last_entry_num = pd.Series(np.where(entries.values, idx_num, np.nan), index=df.index)
    last_entry_num = last_entry_num.ffill()
    bars_since_entry = idx_num - last_entry_num.values

    exit_hold = pd.Series(bars_since_entry == hold_bars, index=df.index) & last_entry_num.notna()

    exits = (is_last_bar_of_week | exit_hold).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits