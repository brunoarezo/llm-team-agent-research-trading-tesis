import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min": (0.3, 3.0, "float"),
    "vol_n": (10, 60, "int"),
    "hold_bars": (2, 30, "int"),
    "weekend_gap_hours": (20.0, 70.0, "float"),
    "fri_z_max": (-3.0, 3.0, "float"),
}


def _reopen_mask(df, weekend_gap_hours):
    idx_series = pd.Series(df.index, index=df.index)
    gap_hours = idx_series.diff().dt.total_seconds() / 3600.0
    gap_hours = gap_hours.fillna(0.0)
    is_reopen = gap_hours >= weekend_gap_hours
    return gap_hours, is_reopen


def indicators(df, gap_min, vol_n, hold_bars, weekend_gap_hours, fri_z_max):
    close = df["close"]
    ret = close.pct_change()

    vol = ret.shift(1).rolling(vol_n, min_periods=vol_n).std()
    z = ret / vol

    gap_hours, is_reopen = _reopen_mask(df, weekend_gap_hours)

    fri_ret = ret.shift(1)
    fri_vol = vol.shift(1)
    fri_z = fri_ret / fri_vol

    prev_close_level = close.shift(1).where(is_reopen)
    prev_close_level = prev_close_level.ffill()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol"] = vol
    out["z"] = z
    out["gap_hours"] = gap_hours
    out["is_reopen"] = is_reopen.astype(float)
    out["fri_ret"] = fri_ret
    out["fri_z"] = fri_z
    out["prev_close_level"] = prev_close_level
    return out


def generate_signals(df, gap_min, vol_n, hold_bars, weekend_gap_hours, fri_z_max):
    ind = indicators(df, gap_min, vol_n, hold_bars, weekend_gap_hours, fri_z_max)
    close = df["close"]

    is_reopen = ind["is_reopen"] > 0.5
    ret = ind["ret"]
    vol = ind["vol"]
    fri_z = ind["fri_z"]

    magnitude_ok = ret.abs() > (gap_min * vol)
    direction_ok = ret < 0
    friday_ok = fri_z <= fri_z_max

    entries = is_reopen & direction_ok & magnitude_ok & friday_ok
    entries = entries.fillna(False).astype(bool)

    exits_time = entries.shift(hold_bars, fill_value=False)

    prev_close_level = ind["prev_close_level"]
    exits_recover = (close >= prev_close_level).fillna(False)

    exits = (exits_time | exits_recover).fillna(False).astype(bool)

    return entries, exits