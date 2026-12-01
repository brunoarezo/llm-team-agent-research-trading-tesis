import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ma_n, entry_z, exit_z, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b
    ma = s.rolling(window=ma_n, min_periods=ma_n).mean()
    sd = s.rolling(window=ma_n, min_periods=ma_n).std()
    z = (s - ma) / sd

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["ma"] = ma
    out["sd"] = sd
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ma_n, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ma_n, entry_z, exit_z, hold_max)
    z = ind["z"]

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    # z valido solo cuando ma/sd estan formados (sin mirar al futuro)
    z_prev = z.shift(1)

    position = 0  # 0 flat, 1 largo spread, -1 corto spread
    bars_in_pos = 0

    z_vals = z_prev.values
    idx = z.index

    for i in range(n):
        zv = z_vals[i]

        if np.isnan(zv):
            continue

        if position == 0:
            if zv < -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zv > entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if abs(zv) < exit_z or bars_in_pos >= hold_max:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if abs(zv) < exit_z or bars_in_pos >= hold_max:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short