import numpy as np
import pandas as pd

PARAM_SPACE = {
    "slow_n": (200, 1500, "int"),
    "fast_n": (20, 150, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.2, "float"),
    "hold_max": (20, 300, "int"),
}


def indicators(df_a, df_b, slow_n, fast_n, entry_z, exit_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)

    min_p_slow = max(2, slow_n // 3)
    slow_mean = s.rolling(slow_n, min_periods=min_p_slow).mean()

    d = s - slow_mean

    min_p_fast = max(2, fast_n // 3)
    d_mean = d.rolling(fast_n, min_periods=min_p_fast).mean()
    d_std = d.rolling(fast_n, min_periods=min_p_fast).std()

    z = (d - d_mean) / d_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=s.index)
    out["s"] = s
    out["slow_mean"] = slow_mean
    out["d"] = d
    out["d_mean"] = d_mean
    out["d_std"] = d_std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, slow_n, fast_n, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, slow_n, fast_n, entry_z, exit_z, hold_max)
    z = ind["z"]
    n = len(z)

    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if position != 0:
                bars_in_trade += 1
            continue

        if position == 0:
            if zi < -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif zi > entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0

        elif position == 1:
            bars_in_trade += 1
            if zi >= -exit_z or bars_in_trade >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_trade = 0

        elif position == -1:
            bars_in_trade += 1
            if zi <= exit_z or bars_in_trade >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short