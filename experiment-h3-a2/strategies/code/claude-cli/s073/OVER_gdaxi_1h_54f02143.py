import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_n": (5, 40, "int"),
    "vol_lookback": (20, 120, "int"),
    "hold_bars": (10, 30, "int"),
    "hora_cierre": (16, 18, "int"),
}


def indicators(df, vol_n, vol_lookback, hold_bars, hora_cierre):
    log_ret = np.log(df["close"] / df["close"].shift(1))

    realized_vol = log_ret.rolling(vol_n, min_periods=vol_n).std()
    vol_median = realized_vol.rolling(vol_lookback, min_periods=vol_lookback).median()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["vol_ratio"] = realized_vol / vol_median
    out["hour"] = df.index.hour
    return out


def generate_signals(df, vol_n, vol_lookback, hold_bars, hora_cierre):
    ind = indicators(df, vol_n, vol_lookback, hold_bars, hora_cierre)

    is_close_bar = ind["hour"] == hora_cierre
    vol_contained = ind["realized_vol"] < ind["vol_median"]

    entries = is_close_bar & vol_contained
    entries = entries.fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)

    n = len(df)
    exit_positions = entry_idx + hold_bars
    valid = exit_positions < n
    exits.iloc[exit_positions[valid]] = True

    return entries, exits