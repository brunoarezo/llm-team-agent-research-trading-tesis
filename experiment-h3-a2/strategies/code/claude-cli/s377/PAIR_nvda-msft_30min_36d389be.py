import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "norm_window": (20, 150, "int"),
    "z_window": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, norm_window, z_window, z_entry, z_exit, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    norm_a = log_a - log_a.rolling(norm_window).mean()
    norm_b = log_b - log_b.rolling(norm_window).mean()

    rel_spread = norm_a - norm_b

    spread_mean = rel_spread.rolling(z_window).mean()
    spread_std = rel_spread.rolling(z_window).std()

    zscore = (rel_spread - spread_mean) / spread_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["rel_spread"] = rel_spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, norm_window, z_window, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, norm_window, z_window, z_entry, z_exit, hold_max)
    z = ind["zscore"]

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if math.isnan(zi):
            bars_in_trade = bars_in_trade + 1 if position != 0 else 0
            continue

        if position == 0:
            if zi < -z_entry:
                entries_long.iat[i] = True
                position = 1
                bars_in_trade = 0
            elif zi > z_entry:
                entries_short.iat[i] = True
                position = -1
                bars_in_trade = 0
        elif position == 1:
            bars_in_trade += 1
            if abs(zi) <= z_exit or bars_in_trade >= hold_max:
                exits_long.iat[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            if abs(zi) <= z_exit or bars_in_trade >= hold_max:
                exits_short.iat[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short