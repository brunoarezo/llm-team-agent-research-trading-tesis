import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (20, 500, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 0.75, "float"),
    "max_hold": (10, 150, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    mean = spread.rolling(window=lookback, min_periods=lookback).mean()
    std = spread.rolling(window=lookback, min_periods=lookback).std(ddof=0)

    z = (spread - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z

    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, max_hold):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, max_hold)
    z = ind["z"]
    n = len(z)

    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_held = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zv = z_vals[i]

        if position == 0:
            if not math.isnan(zv):
                if zv < -entry_z:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_held = 0
                elif zv > entry_z:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_held = 0
        elif position == 1:
            bars_held += 1
            should_exit = False
            if not math.isnan(zv) and abs(zv) <= exit_z:
                should_exit = True
            elif bars_held >= max_hold:
                should_exit = True
            if should_exit:
                exits_long.iloc[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            should_exit = False
            if not math.isnan(zv) and abs(zv) <= exit_z:
                should_exit = True
            elif bars_held >= max_hold:
                should_exit = True
            if should_exit:
                exits_short.iloc[i] = True
                position = 0
                bars_held = 0

    return entries_long, exits_long, entries_short, exits_short