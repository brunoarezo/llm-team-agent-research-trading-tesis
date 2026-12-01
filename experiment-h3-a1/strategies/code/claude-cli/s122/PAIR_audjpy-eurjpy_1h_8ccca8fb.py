import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (5, 200, "int"),
}


def indicators(df_a, df_b, z_win, z_in, z_out, hold_max):
    z_win_i = int(round(z_win))

    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    ratio_mean = log_ratio.rolling(window=z_win_i, min_periods=z_win_i).mean()
    ratio_std = log_ratio.rolling(window=z_win_i, min_periods=z_win_i).std(ddof=0)
    ratio_std_safe = ratio_std.replace(0.0, np.nan)
    zscore = (log_ratio - ratio_mean) / ratio_std_safe

    out = pd.DataFrame(index=close_a.index)
    out["log_ratio"] = log_ratio
    out["ratio_mean"] = ratio_mean
    out["ratio_std"] = ratio_std
    out["zscore"] = zscore
    out["upper_in"] = float(z_in)
    out["lower_in"] = -float(z_in)
    out["upper_out"] = float(z_out)
    out["lower_out"] = -float(z_out)
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, z_win, z_in, z_out, hold_max)
    z = ind["zscore"]
    hold_max_i = int(round(hold_max))

    idx = z.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -z_in:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_in:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max_i:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= hold_max_i:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short