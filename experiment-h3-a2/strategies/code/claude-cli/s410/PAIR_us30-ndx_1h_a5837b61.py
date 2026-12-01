import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_window": (40, 250, "int"),
    "entry_z": (1.5, 2.5, "float"),
    "exit_z": (0.0, 0.6, "float"),
    "stop_z": (4.0, 6.0, "float"),
    "hold_max": (12, 48, "int"),
}


def indicators(df_a, df_b, z_window, entry_z, exit_z, stop_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    s = log_a - log_b
    mean_s = s.rolling(window=z_window, min_periods=z_window).mean()
    std_s = s.rolling(window=z_window, min_periods=z_window).std()

    z = (s - mean_s) / std_s

    ds = s.diff()
    vol_ds = ds.rolling(window=z_window, min_periods=z_window).std()
    vol_decile = vol_ds.rolling(window=500, min_periods=z_window).quantile(0.9)
    regime_ok = vol_ds < vol_decile

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["mean_spread"] = mean_s
    out["std_spread"] = std_s
    out["z"] = z
    out["vol_ds"] = vol_ds
    out["vol_decile_90"] = vol_decile
    out["regime_ok"] = regime_ok

    return out


def generate_signals(df_a, df_b, z_window, entry_z, exit_z, stop_z, hold_max):
    ind = indicators(df_a, df_b, z_window, entry_z, exit_z, stop_z, hold_max)
    z = ind["z"]
    regime_ok = ind["regime_ok"].fillna(False)

    valid = z.notna()

    raw_long_entry = (z < -entry_z) & regime_ok & valid
    raw_short_entry = (z > entry_z) & regime_ok & valid

    n = len(z)
    index = z.index

    long_entries = pd.Series(False, index=index)
    long_exits = pd.Series(False, index=index)
    short_entries = pd.Series(False, index=index)
    short_exits = pd.Series(False, index=index)

    z_vals = z.values
    raw_long_vals = raw_long_entry.values
    raw_short_vals = raw_short_entry.values
    valid_vals = valid.values

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        has_z = valid_vals[i] and not np.isnan(zi)

        if position == 0:
            if raw_long_vals[i]:
                long_entries.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_vals[i]:
                short_entries.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            exit_cond = False
            if has_z:
                if abs(zi) < exit_z:
                    exit_cond = True
                elif abs(zi) > stop_z:
                    exit_cond = True
            if bars_in_pos >= hold_max:
                exit_cond = True
            if exit_cond:
                long_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            exit_cond = False
            if has_z:
                if abs(zi) < exit_z:
                    exit_cond = True
                elif abs(zi) > stop_z:
                    exit_cond = True
            if bars_in_pos >= hold_max:
                exit_cond = True
            if exit_cond:
                short_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return long_entries, long_exits, short_entries, short_exits