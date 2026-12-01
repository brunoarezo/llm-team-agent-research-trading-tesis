import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "spread_n": (20, 150, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "hold_max": (20, 300, "int"),
}


def _vol_norm_returns(df, vol_n):
    log_ret = np.log(df["close"]).diff()
    vol = log_ret.rolling(vol_n).std()
    return log_ret / vol


def indicators(df_a, df_b, vol_n, spread_n, entry_z, hold_max):
    r_norm_a = _vol_norm_returns(df_a, vol_n)
    r_norm_b = _vol_norm_returns(df_b, vol_n)

    diff = r_norm_a - r_norm_b
    spread = diff.rolling(spread_n).sum()
    spread_std = spread.rolling(spread_n).std()
    z = spread / spread_std

    out = pd.DataFrame(index=df_a.index)
    out["r_norm_a"] = r_norm_a
    out["r_norm_b"] = r_norm_b
    out["diff"] = diff
    out["spread"] = spread
    out["spread_std"] = spread_std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, vol_n, spread_n, entry_z, hold_max):
    ind = indicators(df_a, df_b, vol_n, spread_n, entry_z, hold_max)
    z = ind["z"]

    n = len(z)
    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.values

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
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
            if zi >= 0 or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= 0 or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short