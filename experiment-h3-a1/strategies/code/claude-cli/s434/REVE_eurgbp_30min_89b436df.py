import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (20, 110, "int"),
    "z_entry": (1.2, 3.0, "float"),
    "z_exit": (0.2, 1.4, "float"),
    "eff_cap": (0.10, 0.45, "float"),
    "hold_bars": (10, 60, "int"),
}


def indicators(df, n, z_entry, z_exit, eff_cap, hold_bars):
    close = df["close"]

    mean = close.rolling(window=n, min_periods=n).mean()
    std = close.rolling(window=n, min_periods=n).std(ddof=0)
    z = (close - mean) / std.replace(0.0, np.nan)

    net_move = (close - close.shift(n)).abs()
    ret_abs = close.diff().abs()
    path_sum = ret_abs.rolling(window=n, min_periods=n).sum()
    efficiency = net_move / path_sum.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["net_move"] = net_move
    out["path_sum"] = path_sum
    out["efficiency"] = efficiency
    return out


def generate_signals(df, n, z_entry, z_exit, eff_cap, hold_bars):
    ind = indicators(df, n, z_entry, z_exit, eff_cap, hold_bars)
    z = ind["z"]
    efficiency = ind["efficiency"]

    valid = z.notna() & efficiency.notna()

    entry_cond = valid & (z < -z_entry) & (efficiency < eff_cap)
    exit_cond_z = valid & (z > -z_exit)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_vals = entry_cond.to_numpy()
    exit_vals = exit_cond_z.to_numpy()
    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_trade += 1
            if exit_vals[i] or bars_in_trade >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits