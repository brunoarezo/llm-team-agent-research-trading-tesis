import numpy as np
import pandas as pd

PARAM_SPACE = {
    "norm_lb": (10, 80, "int"),
    "z_lb": (20, 150, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _log_spread(df_a, df_b, norm_lb):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    norm_a = log_a - log_a.shift(norm_lb)
    norm_b = log_b - log_b.shift(norm_lb)
    spread = norm_a - norm_b
    return spread


def indicators(df_a, df_b, norm_lb, z_lb, z_in, z_out, hold_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    spread = _log_spread(df_a, df_b, norm_lb)

    mean = spread.rolling(z_lb).mean()
    std = spread.rolling(z_lb).std()
    zscore = (spread - mean) / std.replace(0, np.nan)

    vol_median_250 = std.rolling(250, min_periods=z_lb).median()

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["vol_median_250"] = vol_median_250
    return out


def generate_signals(df_a, df_b, norm_lb, z_lb, z_in, z_out, hold_max):
    vol_cap = 1.5

    ind = indicators(df_a, df_b, norm_lb, z_lb, z_in, z_out, hold_max)
    idx = ind.index

    zscore = ind["zscore"]
    std = ind["std"]
    vol_median_250 = ind["vol_median_250"]

    calm = std <= (vol_cap * vol_median_250)
    valid = zscore.notna() & vol_median_250.notna()

    raw_long_entry = valid & calm & (zscore < -z_in)
    raw_short_entry = valid & calm & (zscore > z_in)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_values = zscore.values
    raw_long_values = raw_long_entry.values
    raw_short_values = raw_short_entry.values
    valid_values = valid.values

    for i in range(len(idx)):
        z = z_values[i]

        if position == 1:
            bars_in_pos += 1
            should_exit = False
            if valid_values[i] and z >= -z_out:
                should_exit = True
            elif bars_in_pos >= hold_max:
                should_exit = True
            if should_exit:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
                continue

        elif position == -1:
            bars_in_pos += 1
            should_exit = False
            if valid_values[i] and z <= z_out:
                should_exit = True
            elif bars_in_pos >= hold_max:
                should_exit = True
            if should_exit:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0
                continue

        if position == 0:
            if raw_long_values[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_values[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short