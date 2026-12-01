import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    mean_a = log_a.rolling(lookback).mean().shift(1)
    std_a = log_a.rolling(lookback).std().shift(1)
    mean_b = log_b.rolling(lookback).mean().shift(1)
    std_b = log_b.rolling(lookback).std().shift(1)

    norm_a = (log_a - mean_a) / std_a
    norm_b = (log_b - mean_b) / std_b

    spread = norm_a - norm_b

    spread_mean = spread.rolling(lookback).mean().shift(1)
    spread_std = spread.rolling(lookback).std().shift(1)

    z = (spread - spread_mean) / spread_std

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max)
    z = ind["z"]

    n = len(z)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi <= -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif zi >= z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if position == 1:
                if abs(zi) <= z_exit or bars_in_trade >= hold_max:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_trade = 0
            elif position == -1:
                if abs(zi) <= z_exit or bars_in_trade >= hold_max:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short