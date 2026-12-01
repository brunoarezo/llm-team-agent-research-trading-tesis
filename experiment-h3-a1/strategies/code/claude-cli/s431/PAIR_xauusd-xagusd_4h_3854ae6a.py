import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lb": (20, 150, "int"),
    "z_in": (0.75, 3.0, "float"),
    "z_exit": (0.0, 0.75, "float"),
    "max_hold": (15, 120, "int"),
}


def indicators(df_a, df_b, lb, z_in, z_exit, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    mean = spread.rolling(window=lb, min_periods=lb).mean()
    std = spread.rolling(window=lb, min_periods=lb).std()

    z = (spread - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, lb, z_in, z_exit, max_hold):
    ind = indicators(df_a, df_b, lb, z_in, z_exit, max_hold)
    z = ind["z"]
    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if position == 0:
            if not np.isnan(zi):
                if zi < -z_in:
                    position = 1
                    bars_in_trade = 0
                    entries_long.iloc[i] = True
                elif zi > z_in:
                    position = -1
                    bars_in_trade = 0
                    entries_short.iloc[i] = True
        else:
            bars_in_trade += 1
            should_exit = False
            if np.isnan(zi):
                should_exit = False
            elif abs(zi) < z_exit:
                should_exit = True
            elif bars_in_trade >= max_hold:
                should_exit = True

            if should_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short