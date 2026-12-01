import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 60, "int"),
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, z_win, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_a = np.log(close_a) - np.log(close_a.shift(1))
    r_b = np.log(close_b) - np.log(close_b.shift(1))

    diff = r_a - r_b
    spread = diff.rolling(lookback).sum()

    spread_mean = spread.rolling(z_win).mean()
    spread_std = spread.rolling(z_win).std()

    z = (spread - spread_mean) / spread_std
    z_shifted = z.shift(1)

    out = pd.DataFrame(index=close_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["z_shifted"] = z_shifted
    return out


def generate_signals(df_a, df_b, lookback, z_win, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback, z_win, z_entry, z_exit, hold_max)
    z = ind["z_shifted"]

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    z_vals = z.values

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_exit = abs(zi) < z_exit or bars_in_pos >= hold_max

            if should_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short