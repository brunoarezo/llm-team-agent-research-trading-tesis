import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 150, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "stop_z": (2.5, 6.0, "float"),
    "hold_max": (10, 300, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    spread_std_safe = spread_std.where(spread_std > 0)

    zscore = (spread - spread_mean) / spread_std_safe

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max)
    z = ind["zscore"]
    idx = z.index
    n = len(z)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    valid = ~np.isnan(z_vals)

    position = 0
    bars_in_position = 0

    for i in range(1, n):
        if not valid[i] or not valid[i - 1]:
            continue

        z_t = z_vals[i]
        z_prev = z_vals[i - 1]

        if position == 0:
            if z_t < -entry_z and z_prev >= -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_position = 0
            elif z_t > entry_z and z_prev <= entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_position = 0

        elif position == 1:
            bars_in_position += 1
            if abs(z_t) < exit_z or abs(z_t) > stop_z or bars_in_position >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_position = 0

        elif position == -1:
            bars_in_position += 1
            if abs(z_t) < exit_z or abs(z_t) > stop_z or bars_in_position >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_position = 0

    return entries_long, exits_long, entries_short, exits_short