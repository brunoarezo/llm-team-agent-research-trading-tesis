import pandas as pd
import numpy as np

PARAM_SPACE = {
    "long_len": (80, 700, "int"),
    "z_len": (20, 180, "int"),
    "entry_z": (1.2, 3.0, "float"),
    "exit_z": (0.0, 0.8, "float"),
    "hold_max": (8, 60, "int"),
}


def _compute(df_a, df_b, long_len, z_len):
    close_a = df_a["close"]
    close_b = df_b["close"]
    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    s = np.log(close_a) - np.log(close_b)
    min_p_long = max(2, long_len // 3)
    mean_long = s.rolling(window=long_len, min_periods=min_p_long).mean()
    res = s - mean_long

    min_p_z = max(2, z_len // 3)
    std_res = res.rolling(window=z_len, min_periods=min_p_z).std()
    z = res / std_res.replace(0, np.nan)

    out = pd.DataFrame(index=idx)
    out["s"] = s
    out["mean_long"] = mean_long
    out["res"] = res
    out["std_res"] = std_res
    out["z"] = z
    return out


def indicators(df_a, df_b, long_len, z_len, entry_z, exit_z, hold_max):
    return _compute(df_a, df_b, long_len, z_len)


def generate_signals(df_a, df_b, long_len, z_len, entry_z, exit_z, hold_max):
    data = _compute(df_a, df_b, long_len, z_len)
    z = data["z"]
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values
    n = len(z_vals)

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if zi < -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short