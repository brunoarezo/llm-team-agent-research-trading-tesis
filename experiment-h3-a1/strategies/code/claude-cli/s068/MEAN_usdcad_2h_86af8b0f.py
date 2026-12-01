import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (15, 60, "int"),
    "entry_z": (1.2, 3.0, "float"),
    "exit_z": (0.0, 1.2, "float"),
    "stop_z": (2.5, 5.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_n, entry_z, exit_z, stop_z, hold_max):
    close = df["close"]

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    sd = close.rolling(window=ma_n, min_periods=ma_n).std(ddof=0)

    z = (close - ma) / sd.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["z"] = z
    out["close_prev"] = close.shift(1)
    return out


def generate_signals(df, ma_n, entry_z, exit_z, stop_z, hold_max):
    ind = indicators(df, ma_n, entry_z, exit_z, stop_z, hold_max)
    z = ind["z"]
    close = df["close"]

    turn_up = close > close.shift(1)

    raw_entry = (z < -entry_z) & turn_up
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    z_vals = z.values
    entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            zi = z_vals[i]
            should_exit = False
            if not math.isnan(zi):
                if zi >= -exit_z:
                    should_exit = True
                elif zi < -stop_z:
                    should_exit = True
            if bars_in_pos >= hold_max:
                should_exit = True

            if should_exit:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0

    return entries, exits