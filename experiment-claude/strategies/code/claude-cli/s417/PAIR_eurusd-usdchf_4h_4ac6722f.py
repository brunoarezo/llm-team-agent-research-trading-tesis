import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 50, "int"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    # ratio = log(eurusd) + log(usdchf) ~= log(eurchf)
    ratio = np.log(close_a) + np.log(close_b)

    mean = ratio.rolling(window=z_window, min_periods=z_window).mean()
    std = ratio.rolling(window=z_window, min_periods=z_window).std(ddof=0)

    zscore = (ratio - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "mean": mean,
            "std": std,
            "zscore": zscore,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max)
    z = ind["zscore"]
    n = len(z)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            # sin dato suficiente para decidir, mantener estado sin señales
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if zi < -z_entry:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entry:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_exit = (abs(zi) < z_exit) or (bars_in_pos >= hold_max)
            if should_exit:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=z.index)
    exits_long = pd.Series(exits_long, index=z.index)
    entries_short = pd.Series(entries_short, index=z.index)
    exits_short = pd.Series(exits_short, index=z.index)

    return entries_long, exits_long, entries_short, exits_short