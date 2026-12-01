import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entry": (1.5, 3.5, "float"),
    "z_exit": (0.1, 1.2, "float"),
    "hold_max": (5, 60, "int"),
}


def _zscore_spread(df_a, df_b, lookback):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))

    std_a = ret_a.rolling(lookback).std()
    std_b = ret_b.rolling(lookback).std()

    norm_a = ret_a / std_a
    norm_b = ret_b / std_b

    cum_a = norm_a.rolling(lookback).sum()
    cum_b = norm_b.rolling(lookback).sum()

    spread = cum_a - cum_b
    spread_mean = spread.rolling(lookback).mean()
    spread_std = spread.rolling(lookback).std()

    z = (spread - spread_mean) / spread_std

    out = pd.DataFrame(index=idx)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["cum_norm_ret_a"] = cum_a
    out["cum_norm_ret_b"] = cum_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    return out


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    return _zscore_spread(df_a, df_b, lookback)


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    data = _zscore_spread(df_a, df_b, lookback)
    z = data["z"].shift(1)

    idx = data.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_trade = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if position != 0:
                bars_in_trade += 1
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
        elif position == 1:
            bars_in_trade += 1
            if abs(zi) <= z_exit or bars_in_trade >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            if abs(zi) <= z_exit or bars_in_trade >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short