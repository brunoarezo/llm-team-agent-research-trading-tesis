import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sma_n": (10, 60, "int"),
    "vol_n": (5, 30, "int"),
    "vol_pct": (50.0, 90.0, "float"),
    "vol_exit_pct": (60.0, 95.0, "float"),
    "max_hold": (10, 80, "int"),
}


def indicators(df, sma_n, vol_n, vol_pct, vol_exit_pct, max_hold):
    close = df["close"]

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_n, min_periods=vol_n).std()

    vol_entry_thresh = realized_vol.rolling(500, min_periods=vol_n).quantile(vol_pct / 100.0)
    vol_exit_thresh = realized_vol.rolling(500, min_periods=vol_n).quantile(vol_exit_pct / 100.0)

    trend_ok = (close > sma).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["realized_vol"] = realized_vol
    out["vol_entry_thresh"] = vol_entry_thresh
    out["vol_exit_thresh"] = vol_exit_thresh
    out["trend_ok"] = trend_ok
    return out


def generate_signals(df, sma_n, vol_n, vol_pct, vol_exit_pct, max_hold):
    ind = indicators(df, sma_n, vol_n, vol_pct, vol_exit_pct, max_hold)

    close = df["close"]
    sma = ind["sma"]
    realized_vol = ind["realized_vol"]
    vol_entry_thresh = ind["vol_entry_thresh"]
    vol_exit_thresh = ind["vol_exit_thresh"]

    trend_up = close > sma
    trend_down = close < sma
    calm = realized_vol < vol_entry_thresh
    stormy = realized_vol > vol_exit_thresh

    raw_entry = trend_up & calm
    raw_exit = trend_down | stormy

    valid = sma.notna() & realized_vol.notna() & vol_entry_thresh.notna() & vol_exit_thresh.notna()
    raw_entry = raw_entry & valid
    raw_exit = raw_exit & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entry_vals = raw_entry.to_numpy()
    exit_vals = raw_exit.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_vals[i] or bars_in_position >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits