import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "vol_window": (10, 100, "int"),
    "vol_max": (1.5, 5.0, "float"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, vol_window, vol_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    mean = spread.rolling(z_window).mean()
    std = spread.rolling(z_window).std()

    z = (spread - mean) / std.replace(0.0, np.nan)

    spread_ret = spread.diff()
    realized_vol = spread_ret.rolling(vol_window).std()
    median_vol = realized_vol.expanding(min_periods=vol_window).median()
    vol_ratio = realized_vol / median_vol.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "spread": spread,
            "mean": mean,
            "std": std,
            "z": z,
            "realized_vol": realized_vol,
            "median_vol": median_vol,
            "vol_ratio": vol_ratio,
        }
    )
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, vol_window, vol_max):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, vol_window, vol_max)

    z = ind["z"]
    vol_ratio = ind["vol_ratio"]

    valid = z.notna() & vol_ratio.notna()
    vol_ok = vol_ratio <= vol_max

    long_entries = valid & vol_ok & (z < -z_entry)
    short_entries = valid & vol_ok & (z > z_entry)

    long_exits = valid & (z >= -z_exit)
    short_exits = valid & (z <= z_exit)

    long_entries = long_entries.fillna(False)
    short_entries = short_entries.fillna(False)
    long_exits = long_exits.fillna(False)
    short_exits = short_exits.fillna(False)

    # Asegurar exclusividad: si ambas entradas coincidieran (no debería ocurrir
    # dado z_entry > 0), se anulan las dos por seguridad.
    both = long_entries & short_entries
    if both.any():
        long_entries = long_entries & ~both
        short_entries = short_entries & ~both

    return long_entries, long_exits, short_entries, short_exits