import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "anchor_n": (100, 400, "int"),
    "z_n": (10, 80, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, anchor_n, z_n, z_in, z_out, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    anchor = spread.rolling(window=anchor_n, min_periods=anchor_n).mean()
    resid = spread - anchor

    mu = resid.rolling(window=z_n, min_periods=z_n).mean()
    sigma = resid.rolling(window=z_n, min_periods=z_n).std(ddof=0)

    zscore = (resid - mu) / sigma.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["anchor"] = anchor
    out["resid"] = resid
    out["mu"] = mu
    out["sigma"] = sigma
    out["zscore"] = zscore

    return out


def generate_signals(df_a, df_b, anchor_n, z_n, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, anchor_n, z_n, z_in, z_out, hold_max)
    z = ind["zscore"]

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            if position == 1:
                exits_long.iloc[i] = True
            elif position == -1:
                exits_short.iloc[i] = True
            position = 0
            bars_in_pos = 0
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