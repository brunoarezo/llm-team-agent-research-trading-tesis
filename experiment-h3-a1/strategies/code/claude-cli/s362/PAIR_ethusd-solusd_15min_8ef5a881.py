import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_len": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "min_std": (0.0005, 0.05, "float"),
    "hold_max": (10, 300, "int"),
}


def indicators(df_a, df_b, z_len, z_entry, z_exit, min_std, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    spread_mean = spread.rolling(window=z_len, min_periods=z_len).mean()
    spread_std = spread.rolling(window=z_len, min_periods=z_len).std()
    zscore = (spread - spread_mean) / spread_std

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_len, z_entry, z_exit, min_std, hold_max):
    ind = indicators(df_a, df_b, z_len, z_entry, z_exit, min_std, hold_max)
    idx = ind.index
    n = len(idx)

    z = ind["zscore"].to_numpy(copy=True)
    std = ind["spread_std"].to_numpy(copy=True)
    z_prev = np.concatenate(([np.nan], z[:-1]))

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        zpi = z_prev[i]
        si = std[i]

        if np.isnan(zi):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if not np.isnan(zpi) and not np.isnan(si) and si > min_std:
                if zi < -z_entry and zpi >= -z_entry:
                    entries_long[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > z_entry and zpi <= z_entry:
                    entries_short[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if abs(zi) < z_exit or bars_in_pos >= hold_max:
                    exits_long[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if abs(zi) < z_exit or bars_in_pos >= hold_max:
                    exits_short[i] = True
                    position = 0
                    bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short