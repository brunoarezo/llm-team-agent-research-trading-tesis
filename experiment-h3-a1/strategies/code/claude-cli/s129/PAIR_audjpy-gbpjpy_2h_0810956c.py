import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "vol_n": (10, 100, "int"),
    "vol_mult": (1.2, 3.0, "float"),
}


def indicators(df_a, df_b, z_n, z_entry, z_exit, vol_n, vol_mult):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    mean_spread = spread.rolling(window=z_n, min_periods=z_n).mean()
    std_spread = spread.rolling(window=z_n, min_periods=z_n).std()

    z = (spread - mean_spread) / std_spread.replace(0, np.nan)

    ret_a = log_a.diff()
    realized_vol = ret_a.rolling(window=vol_n, min_periods=vol_n).std()
    median_vol = realized_vol.rolling(window=500, min_periods=vol_n).median()

    vol_ok = realized_vol <= (vol_mult * median_vol)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["mean_spread"] = mean_spread
    out["std_spread"] = std_spread
    out["z"] = z
    out["realized_vol"] = realized_vol
    out["median_vol"] = median_vol
    out["vol_ok"] = vol_ok

    return out


def generate_signals(df_a, df_b, z_n, z_entry, z_exit, vol_n, vol_mult):
    ind = indicators(df_a, df_b, z_n, z_entry, z_exit, vol_n, vol_mult)

    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)

    valid = z.notna()

    long_entries = (z <= -z_entry) & vol_ok & valid
    short_entries = (z >= z_entry) & vol_ok & valid

    exits_common = (z.abs() <= z_exit) & valid

    long_exits = exits_common.copy()
    short_exits = exits_common.copy()

    long_entries = long_entries & ~short_entries
    short_entries = short_entries & ~long_entries

    long_entries = long_entries.fillna(False)
    short_entries = short_entries.fillna(False)
    long_exits = long_exits.fillna(False)
    short_exits = short_exits.fillna(False)

    return long_entries, long_exits, short_entries, short_exits