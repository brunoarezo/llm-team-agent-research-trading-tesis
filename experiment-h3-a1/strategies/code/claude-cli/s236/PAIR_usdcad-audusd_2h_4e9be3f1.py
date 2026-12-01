import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (10, 80, "int"),
    "anchor_n": (200, 1500, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _spread(df_a, df_b, z_n, anchor_n):
    ret_a = np.log(df_a["close"]).diff()
    ret_b = np.log(df_b["close"]).diff()

    cum_a = ret_a.rolling(z_n, min_periods=z_n).sum()
    cum_b = ret_b.rolling(z_n, min_periods=z_n).sum()

    spread = cum_a - cum_b

    anchor_mean = spread.rolling(anchor_n, min_periods=anchor_n).mean()
    anchor_std = spread.rolling(anchor_n, min_periods=anchor_n).std(ddof=0)

    z = (spread - anchor_mean) / anchor_std.replace(0.0, np.nan)

    return spread, anchor_mean, anchor_std, z


def indicators(df_a, df_b, z_n, anchor_n, z_entry, hold_max):
    spread, anchor_mean, anchor_std, z = _spread(df_a, df_b, z_n, anchor_n)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["anchor_mean"] = anchor_mean
    out["anchor_std"] = anchor_std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, z_n, anchor_n, z_entry, hold_max):
    _, _, _, z = _spread(df_a, df_b, z_n, anchor_n)

    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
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
        else:
            bars_in_pos += 1
            if position == 1:
                if zi >= 0.0 or bars_in_pos >= hold_max:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if zi <= 0.0 or bars_in_pos >= hold_max:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short