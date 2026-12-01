import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_window": (10, 120, "int"),
    "vol_window": (10, 120, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (5, 200, "int"),
}


def indicators(df_a, df_b, ma_window, vol_window, entry_z, exit_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a / close_b)
    spread_ma = log_spread.rolling(window=ma_window, min_periods=ma_window).mean()
    residual = log_spread - spread_ma
    residual_std = residual.rolling(window=vol_window, min_periods=vol_window).std()

    z = residual / residual_std
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = log_spread
    out["spread_ma"] = spread_ma
    out["residual"] = residual
    out["residual_std"] = residual_std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ma_window, vol_window, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ma_window, vol_window, entry_z, exit_z, hold_max)
    z = ind["z"]
    n = len(z)

    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_position = 0

    z_values = z.to_numpy()

    for i in range(n):
        zi = z_values[i]

        if math.isnan(zi):
            if position != 0:
                bars_in_position += 1
            continue

        if position == 0:
            if zi < -entry_z:
                entries_long.iat[i] = True
                position = 1
                bars_in_position = 0
            elif zi > entry_z:
                entries_short.iat[i] = True
                position = -1
                bars_in_position = 0
        elif position == 1:
            bars_in_position += 1
            if abs(zi) < exit_z or bars_in_position >= hold_max:
                exits_long.iat[i] = True
                position = 0
                bars_in_position = 0
        elif position == -1:
            bars_in_position += 1
            if abs(zi) < exit_z or bars_in_position >= hold_max:
                exits_short.iat[i] = True
                position = 0
                bars_in_position = 0

    return entries_long, exits_long, entries_short, exits_short