import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "vol_max": (1.2, 4.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, z_win, z_in, z_out, vol_max, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)

    mean = log_ratio.rolling(window=z_win, min_periods=z_win).mean()
    std = log_ratio.rolling(window=z_win, min_periods=z_win).std()

    z = (log_ratio - mean) / std

    ret = log_ratio.diff()
    realized_vol = ret.rolling(window=z_win, min_periods=z_win).std()
    vol_median = realized_vol.expanding(min_periods=z_win).median()
    vol_ratio = realized_vol / vol_median

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio

    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, vol_max, hold_max):
    ind = indicators(df_a, df_b, z_win, z_in, z_out, vol_max, hold_max)
    z = ind["z"]
    vol_ratio = ind["vol_ratio"]

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    valid = z.notna() & vol_ratio.notna()
    vol_ok = valid & (vol_ratio <= vol_max)

    z_vals = z.values
    vol_ok_vals = vol_ok.values

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        zv = z_vals[i]
        ok = vol_ok_vals[i]

        if position == 0:
            if ok and not np.isnan(zv):
                if zv < -z_in:
                    position = 1
                    bars_in_pos = 0
                    el[i] = True
                elif zv > z_in:
                    position = -1
                    bars_in_pos = 0
                    es[i] = True
        elif position == 1:
            bars_in_pos += 1
            if (not np.isnan(zv) and zv >= -z_out) or bars_in_pos >= hold_max:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if (not np.isnan(zv) and zv <= z_out) or bars_in_pos >= hold_max:
                xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short