import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.0, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df_a, df_b, z_window, entry_z, exit_z, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    mean = log_ratio.rolling(window=z_window, min_periods=z_window).mean()
    std = log_ratio.rolling(window=z_window, min_periods=z_window).std()

    zscore = (log_ratio - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=close_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, z_window, entry_z, exit_z, max_hold):
    ind = indicators(df_a, df_b, z_window, entry_z, exit_z, max_hold)
    zscore = ind["zscore"]

    n = len(zscore)
    entries_long = pd.Series(False, index=zscore.index)
    exits_long = pd.Series(False, index=zscore.index)
    entries_short = pd.Series(False, index=zscore.index)
    exits_short = pd.Series(False, index=zscore.index)

    z_vals = zscore.to_numpy()

    position = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        z = z_vals[i]

        if np.isnan(z):
            continue

        if position == 0:
            if z <= -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif z >= entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if abs(z) <= exit_z or bars_in_pos >= max_hold:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if abs(z) <= exit_z or bars_in_pos >= max_hold:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short