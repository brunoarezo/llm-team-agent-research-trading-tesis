import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_len": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 0.8, "float"),
    "hold_max": (6, 96, "int"),
}


def _spread_stats(df_a, df_b, z_len):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    s = np.log(close_a) - np.log(close_b)

    mean = s.rolling(window=z_len, min_periods=z_len).mean()
    std = s.rolling(window=z_len, min_periods=z_len).std()

    z = (s - mean) / std

    std_pct20 = std.rolling(window=250, min_periods=50).quantile(0.20)

    return idx, s, mean, std, z, std_pct20


def indicators(df_a, df_b, z_len, z_entry, z_exit, hold_max):
    idx, s, mean, std, z, std_pct20 = _spread_stats(df_a, df_b, z_len)

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    out["std_pctl20"] = std_pct20
    out["std_filter_ok"] = std > std_pct20

    return out


def generate_signals(df_a, df_b, z_len, z_entry, z_exit, hold_max):
    idx, s, mean, std, z, std_pct20 = _spread_stats(df_a, df_b, z_len)

    n = len(idx)
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    valid = z.notna() & std.notna() & std_pct20.notna()
    filter_ok = (std > std_pct20) & valid

    z_vals = z.values
    filter_vals = filter_ok.values

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ok = filter_vals[i]

        if position == 0:
            if ok and not math.isnan(zi):
                if zi < -z_entry:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > z_entry:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            if not math.isnan(zi):
                if position == 1:
                    if abs(zi) < z_exit or bars_in_pos >= hold_max:
                        exits_long.iloc[i] = True
                        position = 0
                        bars_in_pos = 0
                elif position == -1:
                    if abs(zi) < z_exit or bars_in_pos >= hold_max:
                        exits_short.iloc[i] = True
                        position = 0
                        bars_in_pos = 0
            else:
                if bars_in_pos >= hold_max:
                    if position == 1:
                        exits_long.iloc[i] = True
                    else:
                        exits_short.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short