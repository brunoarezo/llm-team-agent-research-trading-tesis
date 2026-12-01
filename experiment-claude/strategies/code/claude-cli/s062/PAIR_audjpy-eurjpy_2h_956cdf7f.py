import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 120, "int"),
    "z_stop": (2.5, 6.0, "float"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max, z_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    mean = log_ratio.rolling(window=z_window, min_periods=z_window).mean()
    std = log_ratio.rolling(window=z_window, min_periods=z_window).std()

    z = (log_ratio - mean) / std.replace(0, np.nan)

    vol_percentile = std.rolling(window=500, min_periods=z_window).quantile(0.20)
    active_regime = std > vol_percentile

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["vol_percentile20"] = vol_percentile
    out["active_regime"] = active_regime

    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, hold_max, z_stop):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max, z_stop)
    z = ind["z"]
    active = ind["active_regime"].fillna(False)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    z_vals = z.to_numpy()
    active_vals = active.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        ai = active_vals[i]

        if math.isnan(zi):
            if position != 0:
                bars_in_trade += 1
            continue

        if position == 0:
            if ai and zi < -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif ai and zi > z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0
        elif position == 1:
            bars_in_trade += 1
            if abs(zi) < z_exit or zi <= -z_stop or bars_in_trade >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_trade = 0
        elif position == -1:
            bars_in_trade += 1
            if abs(zi) < z_exit or zi >= z_stop or bars_in_trade >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short