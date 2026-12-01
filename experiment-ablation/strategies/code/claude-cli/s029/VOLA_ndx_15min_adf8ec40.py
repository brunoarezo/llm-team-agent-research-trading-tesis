import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_len": (10, 60, "int"),
    "range_k": (1.8, 4.5, "float"),
    "vol_k": (1.2, 3.0, "float"),
    "max_hold": (4, 40, "int"),
}


def indicators(df, range_len, range_k, vol_k, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    bar_range = high - low
    avg_range = bar_range.rolling(range_len, min_periods=range_len).mean().shift(1)
    avg_volume = volume.rolling(range_len, min_periods=range_len).mean().shift(1)

    range_ratio = bar_range / avg_range
    vol_ratio = volume / avg_volume

    range_pos = (close - low) / bar_range.replace(0, np.nan)

    is_bearish = close < open_
    lower_third = range_pos <= (1.0 / 3.0)

    extreme_range = range_ratio > range_k
    vol_confirm = vol_ratio > vol_k

    capitulation = extreme_range & is_bearish & lower_third & vol_confirm

    entry_mid = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["range_ratio"] = range_ratio
    out["avg_volume"] = avg_volume
    out["vol_ratio"] = vol_ratio
    out["range_pos"] = range_pos
    out["capitulation"] = capitulation
    out["entry_mid"] = entry_mid
    return out


def generate_signals(df, range_len, range_k, vol_k, max_hold):
    ind = indicators(df, range_len, range_k, vol_k, max_hold)

    idx = df.index
    session_hour = idx.hour if hasattr(idx, "hour") else pd.Series(idx).dt.hour.values
    in_session = pd.Series(
        (session_hour >= 9) & (session_hour < 16), index=idx
    )

    entries_raw = ind["capitulation"] & in_session
    entries = entries_raw.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_mid = ind["entry_mid"].values
    close_vals = df["close"].values
    entries_vals = entries.values

    active = False
    entry_pos = -1
    target_mid = np.nan

    for i in range(n):
        if active:
            bars_held = i - entry_pos
            if close_vals[i] >= target_mid or bars_held >= max_hold:
                exits.iloc[i] = True
                active = False

        if not active and entries_vals[i]:
            active = True
            entry_pos = i
            target_mid = entry_mid[i]

    return entries, exits