import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 120, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (5, 40, "int"),
    "vol_pct": (0.70, 0.95, "float"),
}


def indicators(df_a, df_b, z_n, z_in, z_out, hold_max, vol_pct):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    mean_a = log_a.rolling(z_n).mean()
    std_a = log_a.rolling(z_n).std()
    mean_b = log_b.rolling(z_n).mean()
    std_b = log_b.rolling(z_n).std()

    z_a = (log_a - mean_a) / std_a
    z_b = (log_b - mean_b) / std_b

    spread_z = z_a - z_b

    ret_a = log_a.diff()
    vol_a = ret_a.rolling(z_n).std()
    vol_rank = vol_a.rolling(250, min_periods=z_n).rank(pct=True)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread_z"] = spread_z
    out["vol_a"] = vol_a
    out["vol_rank"] = vol_rank
    out["stable"] = vol_rank < vol_pct

    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, hold_max, vol_pct):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, hold_max, vol_pct)
    spread_z = ind["spread_z"]
    stable = ind["stable"].fillna(False)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    sz = spread_z.values
    st = stable.values

    for i in range(n):
        z = sz[i]
        s = st[i]

        if np.isnan(z):
            continue

        if position == 0:
            if z < -z_in and s:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif z > z_in and s:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(z) < z_out or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(z) < z_out or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short