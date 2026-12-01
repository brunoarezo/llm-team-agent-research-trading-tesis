import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (30, 500, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, max_hold):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    mean = log_ratio.rolling(window=lookback, min_periods=lookback).mean()
    std = log_ratio.rolling(window=lookback, min_periods=lookback).std()
    zscore = (log_ratio - mean) / std

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, max_hold):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, max_hold)
    zscore = ind["zscore"]
    idx = zscore.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    bars_in_position = 0

    z_values = zscore.to_numpy()

    for i in range(len(idx)):
        z = z_values[i]

        if np.isnan(z):
            continue

        if position == 0:
            if z < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_position = 0
            elif z > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_position = 0
        else:
            bars_in_position += 1
            if position == 1:
                if abs(z) < z_exit or bars_in_position >= max_hold:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_position = 0
            elif position == -1:
                if abs(z) < z_exit or bars_in_position >= max_hold:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_position = 0

    return entries_long, exits_long, entries_short, exits_short