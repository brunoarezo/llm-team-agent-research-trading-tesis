import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (60, 480, "int"),
    "z_entry": (1.5, 2.5, "float"),
    "z_exit": (0.0, 0.5, "float"),
    "max_hold": (12, 48, "int"),
    "stop_z": (3.5, 4.5, "float"),
}


def _zscore(df_a, df_b, lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = log_a - log_b
    mean = r.rolling(window=lookback, min_periods=lookback).mean()
    std = r.rolling(window=lookback, min_periods=lookback).std()
    z = (r - mean) / std
    return r, mean, std, z


def indicators(df_a, df_b, lookback, z_entry, z_exit, max_hold, stop_z):
    r, mean, std, z = _zscore(df_a, df_b, lookback)
    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, max_hold, stop_z):
    r, mean, std, z = _zscore(df_a, df_b, lookback)
    n = len(z)
    index = df_a.index

    entries_long = pd.Series(False, index=index)
    exits_long = pd.Series(False, index=index)
    entries_short = pd.Series(False, index=index)
    exits_short = pd.Series(False, index=index)

    z_vals = z.values

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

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
            do_exit = False

            if position == 1:
                if abs(zi) < z_exit:
                    do_exit = True
                elif zi < -stop_z:
                    do_exit = True
                elif bars_in_pos >= max_hold:
                    do_exit = True
            elif position == -1:
                if abs(zi) < z_exit:
                    do_exit = True
                elif zi > stop_z:
                    do_exit = True
                elif bars_in_pos >= max_hold:
                    do_exit = True

            if do_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short