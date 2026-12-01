import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "vol_cap": (1.2, 3.0, "float"),
}


def _spread_z(df_a, df_b, z_window):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    mean = spread.rolling(z_window).mean().shift(1)
    std = spread.rolling(z_window).std().shift(1)
    std_safe = std.replace(0.0, np.nan)
    z = (spread - mean) / std_safe

    vol_median = std.rolling(z_window).median().shift(1)

    return spread, mean, std, z, vol_median


def indicators(df_a, df_b, z_window, z_entry, z_exit, z_stop, vol_cap):
    spread, mean, std, z, vol_median = _spread_z(df_a, df_b, z_window)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["z"] = z
    out["vol_median"] = vol_median
    out["vol_ok"] = std <= (vol_cap * vol_median)

    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, z_stop, vol_cap):
    spread, mean, std, z, vol_median = _spread_z(df_a, df_b, z_window)

    vol_ok = std <= (vol_cap * vol_median)
    valid = z.notna() & vol_median.notna()

    abs_z = z.abs()

    entries_long = valid & vol_ok & (z < -z_entry)
    entries_short = valid & vol_ok & (z > z_entry)

    # Garantizar exclusividad mutua (por seguridad, aunque son disjuntas por construcción)
    conflict = entries_long & entries_short
    entries_long = entries_long & ~conflict
    entries_short = entries_short & ~conflict

    exits_common = valid & ((abs_z < z_exit) | (abs_z > z_stop))

    exits_long = exits_common.copy()
    exits_short = exits_common.copy()

    exits_long = exits_long.fillna(False)
    exits_short = exits_short.fillna(False)
    entries_long = entries_long.fillna(False)
    entries_short = entries_short.fillna(False)

    return entries_long, exits_long, entries_short, exits_short