import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_window": (40, 200, "int"),
    "z_entry": (1.5, 2.5, "float"),
    "z_exit": (0.0, 0.6, "float"),
    "z_stop": (3.5, 6.0, "float"),
    "hold_max": (12, 72, "int"),
}


def _common_log_spread(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    log_spread = np.log(close_a) - np.log(close_b)
    return idx, log_spread


def indicators(df_a, df_b, z_window, z_entry, z_exit, z_stop, hold_max):
    idx, log_spread = _common_log_spread(df_a, df_b)

    mean = log_spread.rolling(window=z_window, min_periods=z_window).mean()
    std = log_spread.rolling(window=z_window, min_periods=z_window).std(ddof=0)

    std_safe = std.replace(0.0, np.nan)
    zscore = (log_spread - mean) / std_safe

    out = pd.DataFrame(
        {
            "log_spread": log_spread,
            "mean": mean,
            "std": std,
            "zscore": zscore,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, z_stop, hold_max):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, z_stop, hold_max)
    idx = ind.index
    z = ind["zscore"]
    std = ind["std"]

    valid = std.notna() & (std > 0) & z.notna()

    n = len(idx)
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    z_vals = z.values
    valid_vals = valid.values

    for i in range(n):
        zi = z_vals[i]
        vi = valid_vals[i]

        if position == 0:
            if vi and zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif vi and zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            should_exit = False
            if vi and zi > -z_exit:
                should_exit = True
            elif vi and zi < -z_stop:
                should_exit = True
            elif bars_in_pos >= hold_max:
                should_exit = True
            if should_exit:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            should_exit = False
            if vi and zi < z_exit:
                should_exit = True
            elif vi and zi > z_stop:
                should_exit = True
            elif bars_in_pos >= hold_max:
                should_exit = True
            if should_exit:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short