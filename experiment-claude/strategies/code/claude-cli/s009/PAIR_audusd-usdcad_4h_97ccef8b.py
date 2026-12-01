import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "zwindow": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "max_hold": (5, 60, "int"),
}


def _spread_zscore(df_a, df_b, zwindow):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a + log_b

    mean = spread.rolling(zwindow).mean().shift(1)
    std = spread.rolling(zwindow).std().shift(1)

    zscore = (spread - mean) / std
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    return spread, mean, std, zscore


def indicators(df_a, df_b, zwindow, z_entry, z_exit, z_stop, max_hold):
    spread, mean, std, zscore = _spread_zscore(df_a, df_b, zwindow)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = np.log(df_a["close"])
    out["log_b"] = np.log(df_b["close"])
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, zwindow, z_entry, z_exit, z_stop, max_hold):
    spread, mean, std, zscore = _spread_zscore(df_a, df_b, zwindow)

    n = len(zscore)
    entries_long = pd.Series(False, index=zscore.index)
    exits_long = pd.Series(False, index=zscore.index)
    entries_short = pd.Series(False, index=zscore.index)
    exits_short = pd.Series(False, index=zscore.index)

    position = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    bars_in_pos = 0

    z_values = zscore.to_numpy()

    for i in range(n):
        z = z_values[i]

        if math.isnan(z):
            bars_in_pos = bars_in_pos + 1 if position != 0 else 0
            continue

        if position == 0:
            if z < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif z > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if z > -z_exit or z < -z_stop or bars_in_pos >= max_hold:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if z < z_exit or z > z_stop or bars_in_pos >= max_hold:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short