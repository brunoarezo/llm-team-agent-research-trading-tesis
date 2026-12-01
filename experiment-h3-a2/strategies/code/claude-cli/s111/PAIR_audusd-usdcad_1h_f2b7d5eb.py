import numpy as np
import pandas as pd

PARAM_SPACE = {
    "norm_n": (10, 80, "int"),
    "z_n": (10, 100, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (20, 300, "int"),
}


def indicators(df_a, df_b, norm_n, z_n, z_entry, z_exit, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    norm_a = log_a - log_a.rolling(norm_n).mean()
    norm_b = log_b - log_b.rolling(norm_n).mean()

    spread = norm_a - norm_b

    spread_mean = spread.rolling(z_n).mean()
    spread_std = spread.rolling(z_n).std()

    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore

    return out


def generate_signals(df_a, df_b, norm_n, z_n, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, norm_n, z_n, z_entry, z_exit, hold_max)
    z = ind["zscore"]

    valid = z.notna()

    raw_long_entry = valid & (z < -z_entry)
    raw_short_entry = valid & (z > z_entry)
    exit_zone = valid & (z.abs() < z_exit)

    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    raw_long_entry_vals = raw_long_entry.values
    raw_short_entry_vals = raw_short_entry.values
    exit_zone_vals = exit_zone.values

    for i in range(n):
        if position == 0:
            if raw_long_entry_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 1
            elif raw_short_entry_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 1
        elif position == 1:
            bars_in_pos += 1
            if exit_zone_vals[i] or bars_in_pos > hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_zone_vals[i] or bars_in_pos > hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short