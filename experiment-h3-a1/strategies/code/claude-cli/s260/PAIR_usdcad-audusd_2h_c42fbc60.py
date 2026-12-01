import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_med": (60, 400, "int"),
    "n_dev": (10, 100, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def _spread_stats(df_a, df_b, n_med, n_dev):
    # df_a = audusd, df_b = usdcad
    # log(audusd) - log(1/usdcad) = log(audusd) + log(usdcad)
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a + log_b

    median = spread.rolling(window=n_med, min_periods=n_med).median()
    dev = spread.rolling(window=n_dev, min_periods=n_dev).std(ddof=0)
    dev = dev.replace(0.0, np.nan)

    z = (spread - median) / dev

    return spread, median, dev, z


def indicators(df_a, df_b, n_med, n_dev, z_in, z_out, hold_max):
    spread, median, dev, z = _spread_stats(df_a, df_b, n_med, n_dev)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["median"] = median
    out["dev"] = dev
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, n_med, n_dev, z_in, z_out, hold_max):
    _, _, _, z = _spread_stats(df_a, df_b, n_med, n_dev)

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if position != 0:
                bars_in_pos += 1
                if bars_in_pos >= hold_max:
                    if position == 1:
                        exits_long.iloc[i] = True
                    else:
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