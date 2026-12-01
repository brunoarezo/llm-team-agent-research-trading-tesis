import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_window": (20, 300, "int"),
    "z_entry": (1.2, 3.5, "float"),
    "z_exit": (0.0, 1.2, "float"),
    "max_hold": (6, 100, "int"),
}


def _zscore(df_a, df_b, ma_window):
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])
    ma = log_ratio.rolling(window=ma_window, min_periods=ma_window).mean()
    sd = log_ratio.rolling(window=ma_window, min_periods=ma_window).std()
    z = (log_ratio - ma) / sd.replace(0, np.nan)
    return log_ratio, ma, sd, z


def indicators(df_a, df_b, ma_window, z_entry, z_exit, max_hold):
    log_ratio, ma, sd, z = _zscore(df_a, df_b, ma_window)
    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["ma"] = ma
    out["sd"] = sd
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, ma_window, z_entry, z_exit, max_hold):
    _, _, _, z = _zscore(df_a, df_b, ma_window)

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    z_vals = z.values

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if position == 1:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0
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
            if abs(zi) <= z_exit or bars_in_pos >= max_hold:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) <= z_exit or bars_in_pos >= max_hold:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short