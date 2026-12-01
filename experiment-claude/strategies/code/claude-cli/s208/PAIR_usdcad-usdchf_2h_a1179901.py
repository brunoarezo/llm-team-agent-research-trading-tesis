import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (5, 60, "int"),
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, lookback, z_n, z_in, z_out, hold_max):
    idx = df_a.index
    close_a = df_a["close"]
    close_b = df_b["close"].reindex(idx)

    norm_a = close_a / close_a.shift(lookback)
    norm_b = close_b / close_b.shift(lookback)

    log_ratio = np.log(norm_a / norm_b)
    mean = log_ratio.rolling(z_n).mean()
    std = log_ratio.rolling(z_n).std()
    zscore = (log_ratio - mean) / std

    return pd.DataFrame(
        {
            "norm_a": norm_a,
            "norm_b": norm_b,
            "log_ratio": log_ratio,
            "mean": mean,
            "std": std,
            "zscore": zscore,
        },
        index=idx,
    )


def generate_signals(df_a, df_b, lookback, z_n, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, lookback, z_n, z_in, z_out, hold_max)
    z = ind["zscore"]

    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0
    bars_in_position = 0
    z_vals = z.to_numpy()

    for i in range(len(z_vals)):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_in:
                entries_long.iloc[i] = True
                position = 1
                bars_in_position = 0
            elif zi > z_in:
                entries_short.iloc[i] = True
                position = -1
                bars_in_position = 0

        elif position == 1:
            bars_in_position += 1
            if zi > -z_out or bars_in_position >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_position = 0

        elif position == -1:
            bars_in_position += 1
            if zi < z_out or bars_in_position >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_position = 0

    return entries_long, exits_long, entries_short, exits_short