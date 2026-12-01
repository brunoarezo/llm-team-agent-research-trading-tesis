import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "z_window": (20, 150, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_z(df_a, df_b, lookback, z_window):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    cum_a = ret_a.rolling(lookback).sum()
    cum_b = ret_b.rolling(lookback).sum()

    vol_a = ret_a.rolling(lookback).std()
    vol_b = ret_b.rolling(lookback).std()

    z_a = cum_a / vol_a.replace(0.0, np.nan)
    z_b = cum_b / vol_b.replace(0.0, np.nan)

    spread = z_a - z_b

    spread_mean = spread.rolling(z_window).mean()
    spread_std = spread.rolling(z_window).std()

    spread_z = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    return z_a, z_b, spread, spread_mean, spread_std, spread_z


def indicators(df_a, df_b, lookback, z_window, entry_z, exit_z, hold_max):
    z_a, z_b, spread, spread_mean, spread_std, spread_z = _spread_z(
        df_a, df_b, lookback, z_window
    )

    out = pd.DataFrame(index=df_a.index)
    out["z_usdcad"] = z_a
    out["z_usdchf"] = z_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["spread_z"] = spread_z
    out["entry_upper"] = entry_z
    out["entry_lower"] = -entry_z
    out["exit_band"] = exit_z

    return out


def generate_signals(df_a, df_b, lookback, z_window, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, lookback, z_window, entry_z, exit_z, hold_max)
    spread_z = ind["spread_z"]

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = spread_z.to_numpy()

    for i in range(n):
        z = z_vals[i]

        if math.isnan(z):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if z <= -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif z >= entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(z) <= exit_z or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(z) <= exit_z or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short