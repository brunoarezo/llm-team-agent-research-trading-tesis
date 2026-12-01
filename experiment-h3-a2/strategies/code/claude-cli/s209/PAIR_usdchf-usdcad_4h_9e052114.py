import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (60, 300, "int"),
    "z_entry": (1.5, 3.5, "float"),
    "z_exit": (0.1, 1.2, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ma_n, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    mean = log_ratio.rolling(window=ma_n, min_periods=ma_n).mean()
    std = log_ratio.rolling(window=ma_n, min_periods=ma_n).std(ddof=0)

    zscore = (log_ratio - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ma_n, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, ma_n, z_entry, z_exit, hold_max)
    z = ind["zscore"]
    n = len(z)

    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_values = z.to_numpy()

    for i in range(n):
        zi = z_values[i]

        if math.isnan(zi):
            if position == 1:
                bars_in_pos += 1
            elif position == -1:
                bars_in_pos += 1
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