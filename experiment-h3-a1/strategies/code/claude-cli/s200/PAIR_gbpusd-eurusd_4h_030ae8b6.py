import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "vol_n": (20, 200, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, z_n, z_entry, z_exit, vol_n, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ratio = (log_a - log_b).reindex(close_a.index)

    roll_mean = ratio.rolling(window=z_n, min_periods=z_n).mean()
    roll_std = ratio.rolling(window=z_n, min_periods=z_n).std()

    zscore = (ratio - roll_mean) / roll_std.replace(0.0, np.nan)

    vol_median = roll_std.rolling(window=vol_n, min_periods=vol_n).median()
    vol_expanded = roll_std > vol_median

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "roll_mean": roll_mean,
            "roll_std": roll_std,
            "zscore": zscore,
            "vol_median": vol_median,
            "vol_expanded": vol_expanded,
        },
        index=close_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_n, z_entry, z_exit, vol_n, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entry, z_exit, vol_n, hold_max)
    zscore = ind["zscore"]
    vol_expanded = ind["vol_expanded"].fillna(False)

    idx = zscore.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = zscore.to_numpy()
    vol_vals = vol_expanded.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        z = z_vals[i]
        vol_ok = bool(vol_vals[i])

        if math.isnan(z):
            if position == 0:
                continue
            else:
                bars_in_pos += 1
                continue

        if position == 0:
            if z < -z_entry and vol_ok:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif z > z_entry and vol_ok:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(z) < z_exit or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(z) < z_exit or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short