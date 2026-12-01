import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (5, 60, "int"),
    "std_len": (20, 150, "int"),
    "d_entry": (1.0, 3.5, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, lookback, std_len, d_entry, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_a = np.log(close_a / close_a.shift(lookback))
    r_b = np.log(close_b / close_b.shift(lookback))

    d = r_b - r_a
    d_std = d.rolling(std_len).std()
    d_z = d / d_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["d_std"] = d_std
    out["d_z"] = d_z
    return out


def generate_signals(df_a, df_b, lookback, std_len, d_entry, hold_max):
    ind = indicators(df_a, df_b, lookback, std_len, d_entry, hold_max)
    d_z = ind["d_z"]

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    d_z_vals = d_z.to_numpy()
    prev_dz = np.nan

    for i in range(n):
        dz = d_z_vals[i]

        if not np.isnan(dz):
            if position == 0:
                if dz > d_entry:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif dz < -d_entry:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
            else:
                bars_in_pos += 1
                crossed_zero = False
                if not np.isnan(prev_dz):
                    if position == 1 and (prev_dz > 0 and dz <= 0):
                        crossed_zero = True
                    elif position == -1 and (prev_dz < 0 and dz >= 0):
                        crossed_zero = True

                timed_out = bars_in_pos >= hold_max

                if crossed_zero or timed_out:
                    if position == 1:
                        exits_long.iloc[i] = True
                    else:
                        exits_short.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

        prev_dz = dz

    return entries_long, exits_long, entries_short, exits_short