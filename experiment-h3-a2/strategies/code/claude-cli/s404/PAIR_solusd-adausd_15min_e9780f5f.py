import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_len": (20, 220, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "hold_max": (8, 80, "int"),
    "vol_floor": (0, 60, "int"),
}


def _log_ratio_z(df_a, df_b, z_len, vol_floor):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    mean = log_ratio.rolling(window=z_len, min_periods=z_len).mean()
    std = log_ratio.rolling(window=z_len, min_periods=z_len).std()

    z = (log_ratio - mean) / std.replace(0.0, np.nan)

    vol_percentile = std.rolling(window=z_len, min_periods=z_len).apply(
        lambda s: (s <= s.iloc[-1]).mean() * 100.0, raw=False
    )

    return log_ratio, mean, std, z, vol_percentile


def indicators(df_a, df_b, z_len, z_entry, z_exit, hold_max, vol_floor):
    log_ratio, mean, std, z, vol_percentile = _log_ratio_z(df_a, df_b, z_len, vol_floor)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["vol_percentile"] = vol_percentile
    return out


def generate_signals(df_a, df_b, z_len, z_entry, z_exit, hold_max, vol_floor):
    log_ratio, mean, std, z, vol_percentile = _log_ratio_z(df_a, df_b, z_len, vol_floor)

    n = len(df_a)
    idx = df_a.index

    long_entries = pd.Series(False, index=idx)
    long_exits = pd.Series(False, index=idx)
    short_entries = pd.Series(False, index=idx)
    short_exits = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_vals = vol_percentile.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        voli = vol_vals[i]

        if np.isnan(zi) or np.isnan(voli):
            continue

        if position == 0:
            vol_ok = voli >= vol_floor
            if vol_ok and zi < -z_entry:
                long_entries.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif vol_ok and zi > z_entry:
                short_entries.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi > -z_exit or bars_in_pos >= hold_max:
                long_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi < z_exit or bars_in_pos >= hold_max:
                short_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return long_entries, long_exits, short_entries, short_exits