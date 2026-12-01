import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df_a, df_b, z_win, z_in, z_out, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    spread_mean = spread.rolling(window=z_win, min_periods=z_win).mean()
    spread_std = spread.rolling(window=z_win, min_periods=z_win).std()
    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["entry_upper"] = z_in
    out["entry_lower"] = -z_in
    out["exit_upper"] = z_out
    out["exit_lower"] = -z_out
    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, max_hold):
    ind = indicators(df_a, df_b, z_win, z_in, z_out, max_hold)
    z_values = ind["zscore"].to_numpy()
    n = len(z_values)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_idx = -1

    for i in range(n):
        zi = z_values[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_in:
                entries_long[i] = True
                position = 1
                entry_idx = i
            elif zi > z_in:
                entries_short[i] = True
                position = -1
                entry_idx = i
        elif position == 1:
            bars_held = i - entry_idx
            if zi > -z_out or bars_held >= max_hold:
                exits_long[i] = True
                position = 0
                entry_idx = -1
        elif position == -1:
            bars_held = i - entry_idx
            if zi < z_out or bars_held >= max_hold:
                exits_short[i] = True
                position = 0
                entry_idx = -1

    idx = df_a.index
    return (
        pd.Series(entries_long, index=idx),
        pd.Series(exits_long, index=idx),
        pd.Series(entries_short, index=idx),
        pd.Series(exits_short, index=idx),
    )