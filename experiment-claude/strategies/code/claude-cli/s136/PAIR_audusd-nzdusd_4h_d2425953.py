import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.5, "float"),
    "z_out": (0.1, 1.5, "float"),
    "min_amp": (0.0005, 0.02, "float"),
    "hold_max": (5, 120, "int"),
}


def indicators(df_a, df_b, z_win, z_in, z_out, min_amp, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    mean = log_ratio.rolling(window=z_win, min_periods=z_win).mean()
    std = log_ratio.rolling(window=z_win, min_periods=z_win).std(ddof=0)

    deviation = log_ratio - mean
    z_score = deviation / std.replace(0.0, np.nan)
    abs_deviation = deviation.abs()

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["deviation"] = deviation
    out["abs_deviation"] = abs_deviation
    out["z_score"] = z_score
    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, min_amp, hold_max):
    ind = indicators(df_a, df_b, z_win, z_in, z_out, min_amp, hold_max)
    z = ind["z_score"]
    amp = ind["abs_deviation"]

    valid = z.notna() & amp.notna()

    amp_ok = amp > min_amp

    raw_entries_long = valid & amp_ok & (z < -z_in)
    raw_entries_short = valid & amp_ok & (z > z_in)

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_values = z.values
    raw_long_values = raw_entries_long.values
    raw_short_values = raw_entries_short.values
    valid_values = valid.values

    for i in range(n):
        if not valid_values[i]:
            if position != 0:
                bars_in_pos += 1
            continue

        zi = z_values[i]

        if position == 0:
            if raw_long_values[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_values[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi >= -z_out or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= z_out or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short