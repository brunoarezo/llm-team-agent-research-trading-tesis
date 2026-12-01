import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "off_start": (0, 23, "int"),
    "off_len": (2, 14, "int"),
}


def _off_hours_mask(index, off_start, off_len):
    hour = index.hour
    start = off_start % 24
    end = (start + off_len) % 24
    if start < end:
        return (hour >= start) & (hour < end)
    else:
        # wraps past midnight
        return (hour >= start) | (hour < end)


def indicators(df_a, df_b, z_window, z_entry, z_exit, off_start, off_len):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    mean = log_ratio.rolling(window=z_window, min_periods=z_window).mean()
    std = log_ratio.rolling(window=z_window, min_periods=z_window).std()
    z = (log_ratio - mean) / std

    is_off_hours = pd.Series(
        _off_hours_mask(log_ratio.index, off_start, off_len),
        index=log_ratio.index,
    )

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "mean": mean,
            "std": std,
            "z": z,
            "is_off_hours": is_off_hours,
        }
    )
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, off_start, off_len):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, off_start, off_len)
    z = ind["z"]
    is_off_hours = ind["is_off_hours"]

    valid = z.notna()

    long_entries = valid & is_off_hours & (z < -z_entry)
    short_entries = valid & is_off_hours & (z > z_entry)

    # Mutually exclusive by construction (z cannot be both < -z_entry and > z_entry),
    # but enforce explicitly to be safe.
    overlap = long_entries & short_entries
    long_entries = long_entries & ~overlap
    short_entries = short_entries & ~overlap

    # Exit when |z| < z_exit, OR when American session opens (first bar with
    # hour >= off_start+off_len, i.e. the first bar where is_off_hours is False
    # right after it was True on the previous bar's regime), whichever comes first.
    # Since we don't track open positions here (engine does), we define the exit
    # condition as a boolean per bar that the engine applies to open positions:
    # it's true whenever |z| < z_exit (mean reversion) OR the bar is outside the
    # off-hours window (American session is open).
    exit_condition = valid & ((z.abs() < z_exit) | (~is_off_hours))

    long_exits = exit_condition
    short_exits = exit_condition

    long_entries = long_entries.fillna(False)
    short_entries = short_entries.fillna(False)
    long_exits = long_exits.fillna(False)
    short_exits = short_exits.fillna(False)

    return long_entries, long_exits, short_entries, short_exits