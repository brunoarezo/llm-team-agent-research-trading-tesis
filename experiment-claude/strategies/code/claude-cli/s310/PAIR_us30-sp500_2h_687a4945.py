import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 200, "int"),
    "vol_n": (10, 100, "int"),
    "k_in": (1.0, 3.5, "float"),
    "k_out": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def _spread(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx, "close"].astype(float)
    b = df_b.loc[idx, "close"].astype(float)
    s = np.log(a) - np.log(b)
    return s, idx


def indicators(df_a, df_b, ma_n, vol_n, k_in, k_out, hold_max):
    s, idx = _spread(df_a, df_b)

    ma = s.rolling(window=ma_n, min_periods=ma_n).mean()
    diff = s.diff()
    vol = diff.rolling(window=vol_n, min_periods=vol_n).std()

    z = (s - ma) / vol.replace(0.0, np.nan)

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["spread_ma"] = ma
    out["spread_vol"] = vol
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ma_n, vol_n, k_in, k_out, hold_max):
    ind = indicators(df_a, df_b, ma_n, vol_n, k_in, k_out, hold_max)
    z = ind["z"]
    n = len(z)

    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    position = 0  # 0 = flat, 1 = spread largo, -1 = spread corto
    bars_in_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if zi < -k_in:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > k_in:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi > -k_out or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi < k_out or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short