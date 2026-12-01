import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (5, 60, "int"),
    "lookback_z": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, lookback, lookback_z, entry_z, exit_z, hold_max):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a = log_a - log_a.shift(lookback)
    ret_b = log_b - log_b.shift(lookback)

    diff = ret_a - ret_b

    diff_mean = diff.rolling(window=lookback_z, min_periods=lookback_z).mean()
    diff_std = diff.rolling(window=lookback_z, min_periods=lookback_z).std()
    diff_std_safe = diff_std.replace(0.0, np.nan)

    zscore = (diff - diff_mean) / diff_std_safe

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["diff"] = diff
    out["diff_mean"] = diff_mean
    out["diff_std"] = diff_std
    out["zscore"] = zscore

    return out


def generate_signals(df_a, df_b, lookback, lookback_z, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, lookback, lookback_z, entry_z, exit_z, hold_max)
    z = ind["zscore"]

    idx = df_a.index
    n = len(idx)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()

    position = 0  # 0 flat, 1 largo spread, -1 corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi <= -entry_z:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif zi >= entry_z:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if zi >= -exit_z or bars_in_pos >= hold_max:
                exits_long[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if zi <= exit_z or bars_in_pos >= hold_max:
                exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short