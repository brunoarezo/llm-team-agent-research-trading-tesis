import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (30, 150, "int"),
    "z_in": (1.2, 3.0, "float"),
    "z_out": (0.1, 1.2, "float"),
    "disp_k": (1.1, 2.5, "float"),
    "hold_max": (20, 200, "int"),
}


def indicators(df_a, df_b, z_n, z_in, z_out, disp_k, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    mean = spread.rolling(window=z_n, min_periods=z_n).mean()
    std = spread.rolling(window=z_n, min_periods=z_n).std()

    z = (spread - mean) / std.replace(0, np.nan)

    disp_window = int(round(3 * z_n))
    disp_ref_mean = std.rolling(window=disp_window, min_periods=disp_window).mean()
    disp_ok = std <= (disp_k * disp_ref_mean)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["disp_ref_mean"] = disp_ref_mean
    out["disp_ok"] = disp_ok

    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, disp_k, hold_max):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, disp_k, hold_max)
    z = ind["z"]
    disp_ok = ind["disp_ok"].fillna(False)

    valid = z.notna() & disp_ok

    raw_long_entry = valid & (z < -z_in)
    raw_short_entry = valid & (z > z_in)

    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    raw_long_vals = raw_long_entry.to_numpy()
    raw_short_vals = raw_short_entry.to_numpy()

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        has_z = not np.isnan(zi)

        if position == 0:
            if raw_long_vals[i]:
                position = 1
                bars_in_pos = 1
                el[i] = True
            elif raw_short_vals[i]:
                position = -1
                bars_in_pos = 1
                es[i] = True
        elif position == 1:
            bars_in_pos += 1
            time_stop = bars_in_pos >= hold_max
            z_stop = has_z and (zi >= -z_out)
            if z_stop or time_stop:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            time_stop = bars_in_pos >= hold_max
            z_stop = has_z and (zi <= z_out)
            if z_stop or time_stop:
                xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short