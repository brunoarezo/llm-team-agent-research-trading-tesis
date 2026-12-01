import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_n": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _zscore(close, lookback_n):
    log_price = np.log(close)
    mean = log_price.rolling(window=lookback_n, min_periods=lookback_n).mean()
    std = log_price.rolling(window=lookback_n, min_periods=lookback_n).std()
    z = (log_price - mean) / std.replace(0, np.nan)
    return z


def indicators(df_a, df_b, lookback_n, entry_z, exit_z, hold_max):
    z_a = _zscore(df_a["close"], lookback_n)
    z_b = _zscore(df_b["close"], lookback_n)
    spread = z_a + z_b

    out = pd.DataFrame(index=df_a.index)
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread"] = spread
    out["entry_upper"] = entry_z
    out["entry_lower"] = -entry_z
    out["exit_band"] = exit_z
    return out


def generate_signals(df_a, df_b, lookback_n, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, lookback_n, entry_z, exit_z, hold_max)
    spread = ind["spread"]
    n = len(spread)

    entries_long = pd.Series(False, index=spread.index)
    exits_long = pd.Series(False, index=spread.index)
    entries_short = pd.Series(False, index=spread.index)
    exits_short = pd.Series(False, index=spread.index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_position = 0

    values = spread.values

    for i in range(n):
        v = values[i]

        if np.isnan(v):
            continue

        if position == 0:
            if v < -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_position = 0
            elif v > entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_position = 0
        elif position == 1:
            bars_in_position += 1
            if abs(v) < exit_z or bars_in_position >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_position = 0
        elif position == -1:
            bars_in_position += 1
            if abs(v) < exit_z or bars_in_position >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_position = 0

    return entries_long, exits_long, entries_short, exits_short