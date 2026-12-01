import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_n": (10, 80, "int"),
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.2, "float"),
    "z_stop": (2.5, 6.0, "float"),
}


def indicators(df_a, df_b, vol_n, z_n, z_entry, z_exit, z_stop):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    sigma_a = ret_a.rolling(vol_n, min_periods=vol_n).std()
    sigma_b = ret_b.rolling(vol_n, min_periods=vol_n).std()

    norm_a = log_a / sigma_a
    norm_b = log_b / sigma_b

    spread = norm_a - norm_b

    spread_mean = spread.shift(1).rolling(z_n, min_periods=z_n).mean()
    spread_std = spread.shift(1).rolling(z_n, min_periods=z_n).std()

    z = (spread - spread_mean) / spread_std

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["sigma_a"] = sigma_a
    out["sigma_b"] = sigma_b
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, vol_n, z_n, z_entry, z_exit, z_stop):
    ind = indicators(df_a, df_b, vol_n, z_n, z_entry, z_exit, z_stop)
    z = ind["z"]

    valid = z.notna()

    long_entries = valid & (z < -z_entry)
    short_entries = valid & (z > z_entry)

    exit_cond = valid & ((z.abs() < z_exit) | (z.abs() > z_stop))
    long_exits = exit_cond.copy()
    short_exits = exit_cond.copy()

    long_entries = long_entries & ~short_entries

    long_entries = long_entries.fillna(False)
    long_exits = long_exits.fillna(False)
    short_entries = short_entries.fillna(False)
    short_exits = short_exits.fillna(False)

    return long_entries, long_exits, short_entries, short_exits