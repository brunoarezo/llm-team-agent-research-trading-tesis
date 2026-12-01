import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.2, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, lookback_n, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)

    # Media y desviación calculadas solo con barras cerradas anteriores a la actual.
    mean = log_spread.shift(1).rolling(window=lookback_n, min_periods=lookback_n).mean()
    std = log_spread.shift(1).rolling(window=lookback_n, min_periods=lookback_n).std()

    zscore = (log_spread - mean) / std

    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = log_spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["z_entry"] = z_entry
    out["z_exit"] = z_exit
    return out


def generate_signals(df_a, df_b, lookback_n, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback_n, z_entry, z_exit, hold_max)
    z = ind["zscore"]
    n = len(z)

    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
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
        elif position == 1:
            bars_in_pos += 1
            if zi >= -z_exit or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= z_exit or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short