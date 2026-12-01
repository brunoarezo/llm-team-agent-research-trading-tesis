import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "max_hold": (5, 100, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, max_hold):
    log_ret_a = np.log(df_a["close"]).diff()
    log_ret_b = np.log(df_b["close"]).diff()

    cum_ret_a = log_ret_a.rolling(lookback).sum()
    cum_ret_b = log_ret_b.rolling(lookback).sum()

    mean_a = cum_ret_a.rolling(lookback).mean()
    std_a = cum_ret_a.rolling(lookback).std()
    z_a = (cum_ret_a - mean_a) / std_a.replace(0, np.nan)

    mean_b = cum_ret_b.rolling(lookback).mean()
    std_b = cum_ret_b.rolling(lookback).std()
    z_b = (cum_ret_b - mean_b) / std_b.replace(0, np.nan)

    spread = z_a - z_b

    spread_mean = spread.rolling(lookback).mean()
    spread_std = spread.rolling(lookback).std()
    spread_z = (spread - spread_mean) / spread_std.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["cum_ret_a"] = cum_ret_a
    out["cum_ret_b"] = cum_ret_b
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["spread_z"] = spread_z
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, max_hold):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, max_hold)
    spread_z = ind["spread_z"]

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    z_values = spread_z.values

    for i in range(n):
        z = z_values[i]

        if np.isnan(z):
            bars_in_trade = bars_in_trade + 1 if position != 0 else 0
            continue

        if position == 0:
            if z < -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif z > entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0
        elif position == 1:
            bars_in_trade += 1
            if abs(z) <= exit_z or bars_in_trade >= max_hold:
                exits_long.iloc[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            if abs(z) <= exit_z or bars_in_trade >= max_hold:
                exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short