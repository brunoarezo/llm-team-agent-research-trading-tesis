import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    mean = spread.rolling(lookback).mean().shift(1)
    std = spread.rolling(lookback).std().shift(1)

    valid = std > 0
    z = pd.Series(np.nan, index=spread.index)
    z[valid] = (spread[valid] - mean[valid]) / std[valid]

    n_valid = spread.expanding().count()
    has_history = n_valid >= (lookback + 1)
    z[~has_history] = np.nan

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max)
    z = ind["zscore"]
    idx = z.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.values
    position = 0  # 0 flat, 1 largo spread, -1 corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valid = not np.isnan(zi)

        if position == 0:
            if valid and zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 1
            elif valid and zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 1
        elif position == 1:
            bars_in_pos += 1
            should_exit = (valid and abs(zi) < z_exit) or (bars_in_pos >= hold_max)
            if should_exit:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            should_exit = (valid and abs(zi) < z_exit) or (bars_in_pos >= hold_max)
            if should_exit:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short