import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_len": (20, 300, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _zscore(df_a, df_b, z_len):
    log_ratio = np.log(df_a["close"] / df_b["close"])
    mean = log_ratio.rolling(window=z_len, min_periods=z_len).mean()
    std = log_ratio.rolling(window=z_len, min_periods=z_len).std()
    z = (log_ratio - mean) / std.replace(0.0, np.nan)
    return log_ratio, mean, std, z


def indicators(df_a, df_b, z_len, z_entry, z_exit, hold_max):
    log_ratio, mean, std, z = _zscore(df_a, df_b, z_len)
    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, z_len, z_entry, z_exit, hold_max):
    _, _, _, z = _zscore(df_a, df_b, z_len)

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi <= -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi >= z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if (zi >= -z_exit) or (bars_in_pos >= hold_max):
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if (zi <= z_exit) or (bars_in_pos >= hold_max):
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short