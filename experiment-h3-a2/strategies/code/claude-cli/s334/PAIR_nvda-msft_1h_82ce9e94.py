import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_len": (40, 120, "int"),
    "z_in": (1.5, 2.5, "float"),
    "z_out": (0.0, 0.5, "float"),
    "hold_max": (10, 25, "int"),
}


def indicators(df_a, df_b, z_len, z_in, z_out, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)
    mean = log_ratio.rolling(window=z_len, min_periods=z_len).mean()
    std = log_ratio.rolling(window=z_len, min_periods=z_len).std()

    z = (log_ratio - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, z_len, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, z_len, z_in, z_out, hold_max)
    z = ind["z"]
    n = len(z)

    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi <= -z_in:
                position = 1
                bars_in_pos = 0
                entries_long.iloc[i] = True
            elif zi >= z_in:
                position = -1
                bars_in_pos = 0
                entries_short.iloc[i] = True
        elif position == 1:
            bars_in_pos += 1
            if zi >= -z_out or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= z_out or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short