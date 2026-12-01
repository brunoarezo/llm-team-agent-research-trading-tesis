import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "vol_n": (5, 30, "int"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, lookback, z_entry, z_exit, vol_n, hold_max):
    close = df["close"]

    mean = close.rolling(lookback, min_periods=lookback).mean()
    std = close.rolling(lookback, min_periods=lookback).std()
    z = (close - mean) / std.replace(0, np.nan)

    ret = close.pct_change()
    vol = ret.rolling(vol_n, min_periods=vol_n).std()

    calm_q = vol.rolling(500, min_periods=vol_n).quantile(0.5)
    break_q = vol.rolling(500, min_periods=vol_n).quantile(0.9)

    hour = df.index.hour
    in_session = pd.Series(
        (hour >= 7) & (hour < 16), index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["z"] = z
    out["vol"] = vol
    out["calm_q"] = calm_q
    out["break_q"] = break_q
    out["in_session"] = in_session
    return out


def generate_signals(df, lookback, z_entry, z_exit, vol_n, hold_max):
    ind = indicators(df, lookback, z_entry, z_exit, vol_n, hold_max)

    z = ind["z"]
    vol = ind["vol"]
    calm_q = ind["calm_q"]
    break_q = ind["break_q"]
    in_session = ind["in_session"]

    valid = z.notna() & vol.notna() & calm_q.notna() & break_q.notna()

    calm_regime = vol < calm_q
    break_regime = vol > break_q

    entry_cond = (
        valid
        & (z <= -z_entry)
        & calm_regime
        & in_session
    )

    exit_cond = valid & ((z >= -z_exit) | break_regime)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_arr = entry_cond.to_numpy()
    exit_arr = exit_cond.to_numpy()
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits