import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "beta_n": (20, 200, "int"),
    "z_n": (10, 100, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def _spread_and_z(df_a, df_b, beta_n, z_n):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    cov_ab = log_a.rolling(beta_n).cov(log_b)
    var_b = log_b.rolling(beta_n).var()
    beta = (cov_ab / var_b).shift(1)

    spread = log_a - beta * log_b

    mean = spread.rolling(z_n).mean().shift(1)
    std = spread.rolling(z_n).std().shift(1)
    z = (spread - mean) / std

    return log_a, log_b, beta, spread, mean, std, z


def indicators(df_a, df_b, beta_n, z_n, z_entry, z_exit, hold_max):
    log_a, log_b, beta, spread, mean, std, z = _spread_and_z(df_a, df_b, beta_n, z_n)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["beta"] = beta
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, beta_n, z_n, z_entry, z_exit, hold_max):
    _, _, _, _, _, _, z = _spread_and_z(df_a, df_b, beta_n, z_n)

    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.values

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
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
        else:
            bars_in_pos += 1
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

    return entries_long, exits_long, entries_short, exits_short