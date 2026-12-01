import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "anchor_len": (60, 400, "int"),
    "vol_len": (10, 80, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, anchor_len, vol_len, z_entry, z_exit, hold_max):
    common_index = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_index, "close"]
    close_b = df_b.loc[common_index, "close"]

    r = np.log(close_a) - np.log(close_b)

    min_anchor = max(2, anchor_len // 2)
    min_vol = max(2, vol_len // 2)

    anchor_mean = r.rolling(window=anchor_len, min_periods=min_anchor).mean()
    vol_std = r.rolling(window=vol_len, min_periods=min_vol).std()

    z = (r - anchor_mean) / vol_std.replace(0, np.nan)

    out = pd.DataFrame(index=common_index)
    out["log_ratio"] = r
    out["anchor_mean"] = anchor_mean
    out["vol_std"] = vol_std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, anchor_len, vol_len, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, anchor_len, vol_len, z_entry, z_exit, hold_max)
    z = ind["z"]
    idx = z.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_position = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            if position != 0:
                bars_in_position += 1
                if bars_in_position >= hold_max:
                    if position == 1:
                        exits_long.iloc[i] = True
                    else:
                        exits_short.iloc[i] = True
                    position = 0
                    bars_in_position = 0
            continue

        if position == 0:
            if zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_position = 0
            elif zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_position = 0
        else:
            bars_in_position += 1
            should_exit = abs(zi) < z_exit or bars_in_position >= hold_max
            if should_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_position = 0

    return entries_long, exits_long, entries_short, exits_short