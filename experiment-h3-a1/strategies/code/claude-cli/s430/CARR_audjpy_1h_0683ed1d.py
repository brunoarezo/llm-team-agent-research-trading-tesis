import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "hold_bars": (3, 12, "int"),
    "vol_lookback": (10, 100, "int"),
    "vol_cap_pct": (0.70, 0.98, "float"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, entry_hour, hold_bars, vol_lookback, vol_cap_pct, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(vol_lookback, min_periods=vol_lookback).mean()

    ret = close.pct_change()
    realized_vol = ret.rolling(vol_lookback, min_periods=vol_lookback).std()

    year_bars = 24 * 365
    vol_threshold = realized_vol.rolling(
        year_bars, min_periods=vol_lookback
    ).quantile(vol_cap_pct)

    hour = df.index.hour
    is_entry_hour = pd.Series(hour == entry_hour, index=df.index)

    out = pd.DataFrame({
        "atr": atr,
        "realized_vol": realized_vol,
        "vol_threshold": vol_threshold,
        "is_entry_hour": is_entry_hour.astype(float),
    }, index=df.index)

    return out


def generate_signals(df, entry_hour, hold_bars, vol_lookback, vol_cap_pct, stop_atr):
    ind = indicators(df, entry_hour, hold_bars, vol_lookback, vol_cap_pct, stop_atr)
    close = df["close"]

    vol_ok = ind["realized_vol"] <= ind["vol_threshold"]
    is_entry_hour = ind["is_entry_hour"] > 0.5

    valid = ind["realized_vol"].notna() & ind["vol_threshold"].notna() & ind["atr"].notna()

    entries = is_entry_hour & vol_ok & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    atr_vals = ind["atr"].to_numpy()

    in_position = False
    pos_entry_pos = -1
    pos_entry_price = np.nan
    pos_atr = np.nan

    entry_set = set(entry_idx.tolist())
    exits_arr = np.zeros(n, dtype=bool)
    entries_arr = entries.to_numpy().copy()

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                pos_entry_pos = i
                pos_entry_price = close_vals[i]
                pos_atr = atr_vals[i]
        else:
            # prevent re-entry while already in position
            if entries_arr[i]:
                entries_arr[i] = False

            bars_held = i - pos_entry_pos
            drawdown_stop = False
            if not np.isnan(pos_atr) and pos_atr > 0:
                drop = pos_entry_price - close_vals[i]
                if drop > stop_atr * pos_atr:
                    drawdown_stop = True

            time_stop = bars_held >= hold_bars

            if time_stop or drawdown_stop:
                exits_arr[i] = True
                in_position = False
                pos_entry_pos = -1
                pos_entry_price = np.nan
                pos_atr = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits