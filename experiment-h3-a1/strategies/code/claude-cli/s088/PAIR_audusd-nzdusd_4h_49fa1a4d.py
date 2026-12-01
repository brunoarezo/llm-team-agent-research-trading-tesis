import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "anchor_bars": (40, 300, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, anchor_bars, entry_z, exit_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    anchor = r.rolling(anchor_bars, min_periods=anchor_bars).median()
    dev = r - anchor
    s = dev.rolling(anchor_bars, min_periods=anchor_bars).std()

    z = dev / s

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["anchor"] = anchor
    out["dev"] = dev
    out["s"] = s
    out["z"] = z
    return out


def generate_signals(df_a, df_b, anchor_bars, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, anchor_bars, entry_z, exit_z, hold_max)
    z = ind["z"]
    valid = z.notna()

    entries_long = (z < -entry_z) & valid
    entries_short = (z > entry_z) & valid
    exit_condition = (z.abs() < exit_z) & valid

    n = len(z)
    entries_long_out = pd.Series(False, index=z.index)
    exits_long_out = pd.Series(False, index=z.index)
    entries_short_out = pd.Series(False, index=z.index)
    exits_short_out = pd.Series(False, index=z.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = z.values
    entries_long_vals = entries_long.values
    entries_short_vals = entries_short.values
    exit_vals = exit_condition.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        if position == 0:
            if entries_long_vals[i]:
                entries_long_out.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif entries_short_vals[i]:
                entries_short_out.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_exit = exit_vals[i] or bars_in_pos >= hold_max
            if should_exit:
                if position == 1:
                    exits_long_out.iloc[i] = True
                else:
                    exits_short_out.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long_out, exits_long_out, entries_short_out, exits_short_out