import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),
    "entry_hour": (0, 23, "int"),
    "lookback_bars": (3, 30, "int"),
    "hold_bars": (2, 30, "int"),
    "atr_mult": (0.5, 4.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, entry_dow, entry_hour, lookback_bars, hold_bars, atr_mult):
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    prev_dow = df.index.to_series().shift(1).dt.dayofweek
    prev_hour = df.index.to_series().shift(1).dt.hour

    lookback_ret = (prev_close / prev_close.shift(lookback_bars)) - 1.0

    prev_volume = volume.shift(1)
    vol_median_100 = prev_volume.rolling(window=100, min_periods=20).median()

    tr = _true_range(df)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["prev_dow"] = prev_dow
    out["prev_hour"] = prev_hour
    out["lookback_ret"] = lookback_ret
    out["prev_volume"] = prev_volume
    out["vol_median_100"] = vol_median_100
    out["atr14"] = atr14
    return out


def generate_signals(df, entry_dow, entry_hour, lookback_bars, hold_bars, atr_mult):
    ind = indicators(df, entry_dow, entry_hour, lookback_bars, hold_bars, atr_mult)
    close = df["close"]
    n = len(df)

    max_hold_within_week = 24 * 5
    effective_hold = min(hold_bars, max_hold_within_week)

    time_ok = (ind["prev_dow"] == entry_dow) & (ind["prev_hour"] == entry_hour)
    weakness_ok = ind["lookback_ret"] < 0.0
    activity_ok = ind["prev_volume"] > ind["vol_median_100"]

    entries = (time_ok & weakness_ok & activity_ok).fillna(False)

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = ind["atr14"].to_numpy()

    exits = np.zeros(n, dtype=bool)

    entry_idx = np.where(entries_arr)[0]
    for i in entry_idx:
        entry_price = close_arr[i]
        atr_val = atr_arr[i]
        if np.isnan(entry_price) or np.isnan(atr_val):
            continue
        threshold = atr_mult * atr_val
        target_price = entry_price + threshold

        last_idx = min(i + effective_hold, n - 1)
        exit_pos = last_idx
        for j in range(i + 1, last_idx + 1):
            if close_arr[j] - entry_price >= threshold:
                exit_pos = j
                break
        exits[exit_pos] = True

    exits = pd.Series(exits, index=df.index)

    return entries, exits