import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 150, "int"),
}


def _normalized_cum_return(close, lookback):
    log_ret = np.log(close / close.shift(1))
    cum_ret = log_ret.rolling(lookback).sum()
    vol = log_ret.rolling(lookback).std()
    return cum_ret / vol.replace(0, np.nan)


def indicators(df_a, df_b, lookback, z_window, z_entry, z_exit, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    norm_a = _normalized_cum_return(close_a, lookback)
    norm_b = _normalized_cum_return(close_b, lookback)

    spread = norm_a - norm_b
    spread_mean = spread.rolling(z_window).mean()
    spread_std = spread.rolling(z_window).std()
    zscore = (spread - spread_mean) / spread_std.replace(0, np.nan)

    out = pd.DataFrame(index=idx)
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, lookback, z_window, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback, z_window, z_entry, z_exit, hold_max)
    idx = ind.index
    z = ind["zscore"]

    n = len(idx)
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_position = 0

    z_vals = z.values

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if position != 0:
                bars_in_position += 1
            continue

        if position == 0:
            if zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_position = 0
            elif zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_position = 0
        elif position == 1:
            bars_in_position += 1
            if abs(zi) < z_exit or bars_in_position >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_position = 0
        elif position == -1:
            bars_in_position += 1
            if abs(zi) < z_exit or bars_in_position >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_position = 0

    return entries_long, exits_long, entries_short, exits_short