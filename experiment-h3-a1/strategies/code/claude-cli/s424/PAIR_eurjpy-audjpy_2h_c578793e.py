import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_window": (15, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.0, "float"),
    "hold_max": (6, 80, "int"),
}


def _spread_and_zscore(df_a, df_b, z_window):
    close_a = df_a["close"]
    close_b = df_b["close"]
    spread = np.log(close_a) - np.log(close_b)
    mean = spread.rolling(window=z_window, min_periods=z_window).mean()
    std = spread.rolling(window=z_window, min_periods=z_window).std()
    z = (spread - mean) / std
    std_pct10 = std.rolling(window=250, min_periods=z_window).quantile(0.10)
    return spread, mean, std, z, std_pct10


def indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max):
    spread, mean, std, z, std_pct10 = _spread_and_zscore(df_a, df_b, z_window)
    valid_std = std > std_pct10

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    out["std_pct10"] = std_pct10
    out["valid_std"] = valid_std
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, hold_max):
    spread, mean, std, z, std_pct10 = _spread_and_zscore(df_a, df_b, z_window)
    valid_std = std > std_pct10

    n = len(spread)
    long_entries = pd.Series(False, index=spread.index)
    long_exits = pd.Series(False, index=spread.index)
    short_entries = pd.Series(False, index=spread.index)
    short_exits = pd.Series(False, index=spread.index)

    z_vals = z.to_numpy()
    valid_vals = valid_std.to_numpy()

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = valid_vals[i]

        if np.isnan(zi):
            continue

        if position == 1:
            bars_in_pos += 1
            if abs(zi) <= z_exit or bars_in_pos >= hold_max:
                long_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0
            continue

        if position == -1:
            bars_in_pos += 1
            if abs(zi) <= z_exit or bars_in_pos >= hold_max:
                short_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0
            continue

        # position == 0: look for new entries
        if not vi:
            continue

        if zi < -z_entry:
            long_entries.iloc[i] = True
            position = 1
            bars_in_pos = 0
        elif zi > z_entry:
            short_entries.iloc[i] = True
            position = -1
            bars_in_pos = 0

    return long_entries, long_exits, short_entries, short_exits