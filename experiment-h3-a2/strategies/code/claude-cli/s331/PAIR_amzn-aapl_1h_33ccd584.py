import numpy as np
import pandas as pd

PARAM_SPACE = {
    "len_z": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, len_z, z_in, z_out, z_stop, hold_max):
    eps = 1e-12

    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    s = log_a - log_b
    mu = s.rolling(window=len_z, min_periods=len_z).mean()
    sigma = s.rolling(window=len_z, min_periods=len_z).std()

    z = (s - mu) / (sigma + eps)

    out = pd.DataFrame(index=s.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = s
    out["mu"] = mu
    out["sigma"] = sigma
    out["z"] = z

    return out


def generate_signals(df_a, df_b, len_z, z_in, z_out, z_stop, hold_max):
    ind = indicators(df_a, df_b, len_z, z_in, z_out, z_stop, hold_max)
    z = ind["z"]

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if zi <= -z_in:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi >= z_in:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            revert = abs(zi) <= z_out
            blown = abs(zi) >= z_stop
            timeout = bars_in_pos >= hold_max

            if revert or blown or timeout:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short