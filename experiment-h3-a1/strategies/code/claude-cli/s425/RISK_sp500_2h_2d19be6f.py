import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_window": (8, 40, "int"),
    "vol_rank_min": (0.6, 0.95, "float"),
    "rank_lookback": (200, 1000, "int"),
    "hold_bars": (4, 40, "int"),
}


def indicators(df, vol_window, vol_rank_min, rank_lookback, hold_bars):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    vol = log_ret.rolling(window=vol_window, min_periods=vol_window).std()

    def pct_rank(window):
        if window.isna().any():
            return np.nan
        last = window.iloc[-1]
        return (window <= last).mean()

    vol_rank = vol.rolling(window=rank_lookback, min_periods=rank_lookback).apply(
        pct_rank, raw=False
    )

    rolling_min_close = close.rolling(window=vol_window, min_periods=vol_window).min()

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "vol": vol,
            "vol_rank": vol_rank,
            "rolling_min_close": rolling_min_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_window, vol_rank_min, rank_lookback, hold_bars):
    close = df["close"]
    ind = indicators(df, vol_window, vol_rank_min, rank_lookback, hold_bars)

    vol = ind["vol"]
    vol_rank = ind["vol_rank"]
    rolling_min_close = ind["rolling_min_close"]

    vol_prev = vol.shift(1)
    close_prev = close.shift(1)

    valid = vol.notna() & vol_prev.notna() & vol_rank.notna() & close_prev.notna()

    entry_cond = (
        valid
        & (vol_rank >= vol_rank_min)
        & (vol < vol_prev)
        & (close > close_prev)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_arr = entry_cond.values
    vol_rank_arr = vol_rank.values
    close_arr = close.values
    rolling_min_arr = rolling_min_close.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            exit_now = False

            if bars_held >= hold_bars:
                exit_now = True

            vr = vol_rank_arr[i]
            if not np.isnan(vr) and vr < 0.5:
                exit_now = True

            rmin = rolling_min_arr[i]
            if not np.isnan(rmin) and close_arr[i] < rmin:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits