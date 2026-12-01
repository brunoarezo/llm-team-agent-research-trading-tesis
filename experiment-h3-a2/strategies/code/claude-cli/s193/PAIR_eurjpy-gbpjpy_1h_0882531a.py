import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, n_z, z_in, z_out, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    spread_mean = spread.rolling(window=n_z, min_periods=n_z).mean()
    spread_std = spread.rolling(window=n_z, min_periods=n_z).std()
    zscore = (spread - spread_mean) / spread_std

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
        },
        index=spread.index,
    )
    return out


def generate_signals(df_a, df_b, n_z, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, n_z, z_in, z_out, hold_max)
    z = ind["zscore"]
    idx = z.index
    n = len(idx)

    z_prev = z.shift(1)
    long_cross = (z < -z_in) & (z_prev >= -z_in)
    short_cross = (z > z_in) & (z_prev <= z_in)

    z_vals = z.to_numpy()
    long_cross_vals = long_cross.to_numpy()
    short_cross_vals = short_cross.to_numpy()

    entries_long = [False] * n
    exits_long = [False] * n
    entries_short = [False] * n
    exits_short = [False] * n

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valid = not np.isnan(zi)
        exited_this_bar = False

        if position == 1:
            bars_in_pos += 1
            if valid and (abs(zi) < z_out or bars_in_pos >= hold_max):
                exits_long[i] = True
                position = 0
                bars_in_pos = 0
                exited_this_bar = True
        elif position == -1:
            bars_in_pos += 1
            if valid and (abs(zi) < z_out or bars_in_pos >= hold_max):
                exits_short[i] = True
                position = 0
                bars_in_pos = 0
                exited_this_bar = True

        if position == 0 and valid and not exited_this_bar:
            if long_cross_vals[i]:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif short_cross_vals[i]:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=idx, dtype=bool)
    exits_long = pd.Series(exits_long, index=idx, dtype=bool)
    entries_short = pd.Series(entries_short, index=idx, dtype=bool)
    exits_short = pd.Series(exits_short, index=idx, dtype=bool)

    return entries_long, exits_long, entries_short, exits_short