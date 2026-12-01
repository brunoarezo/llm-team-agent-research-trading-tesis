import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_n": (1, 10, "int"),
    "lookback": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "asym_ratio": (1.5, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ret_n, lookback, z_in, asym_ratio, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a / close_a.shift(ret_n))
    ret_b = np.log(close_b / close_b.shift(ret_n))

    dispersion = ret_a - ret_b
    mean_d = dispersion.rolling(lookback).mean()
    std_d = dispersion.rolling(lookback).std()
    zscore = (dispersion - mean_d) / std_d

    abs_a = ret_a.abs()
    abs_b = ret_b.abs()
    eps = 1e-12
    ratio = np.maximum(abs_a, abs_b) / (np.minimum(abs_a, abs_b) + eps)
    one_sided = ratio >= asym_ratio

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["dispersion"] = dispersion
    out["mean_d"] = mean_d
    out["std_d"] = std_d
    out["zscore"] = zscore
    out["ratio"] = ratio
    out["one_sided"] = one_sided
    return out


def generate_signals(df_a, df_b, ret_n, lookback, z_in, asym_ratio, hold_max):
    ind = indicators(df_a, df_b, ret_n, lookback, z_in, asym_ratio, hold_max)

    zscore = ind["zscore"]
    dispersion = ind["dispersion"]
    one_sided = ind["one_sided"]

    long_cond = (zscore < -z_in) & one_sided
    short_cond = (zscore > z_in) & one_sided
    valid = zscore.notna() & dispersion.notna()

    n = len(df_a)
    d_vals = dispersion.values
    long_vals = long_cond.fillna(False).values
    short_vals = short_cond.fillna(False).values
    valid_vals = valid.values

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0
    bars_held = 0
    prev_d = np.nan

    for i in range(n):
        d = d_vals[i]
        just_exited = False

        if position == 1:
            bars_held += 1
            cross = (not np.isnan(prev_d)) and (prev_d < 0) and (d >= 0)
            if cross or bars_held >= hold_max:
                exits_long[i] = True
                position = 0
                bars_held = 0
                just_exited = True
        elif position == -1:
            bars_held += 1
            cross = (not np.isnan(prev_d)) and (prev_d > 0) and (d <= 0)
            if cross or bars_held >= hold_max:
                exits_short[i] = True
                position = 0
                bars_held = 0
                just_exited = True

        if position == 0 and not just_exited and valid_vals[i]:
            if long_vals[i]:
                entries_long[i] = True
                position = 1
                bars_held = 0
            elif short_vals[i]:
                entries_short[i] = True
                position = -1
                bars_held = 0

        if not np.isnan(d):
            prev_d = d

    idx = df_a.index
    return (
        pd.Series(entries_long, index=idx),
        pd.Series(exits_long, index=idx),
        pd.Series(entries_short, index=idx),
        pd.Series(exits_short, index=idx),
    )