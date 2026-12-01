import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "min_vol": (0.0001, 0.01, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df_a, df_b, z_n, z_entry, z_exit, min_vol, max_hold):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    mean = spread.rolling(window=z_n, min_periods=z_n).mean()
    std = spread.rolling(window=z_n, min_periods=z_n).std()

    z = (spread - mean) / std.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, z_n, z_entry, z_exit, min_vol, max_hold):
    ind = indicators(df_a, df_b, z_n, z_entry, z_exit, min_vol, max_hold)
    z = ind["z"]
    std = ind["std"]

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    vol_ok = std > min_vol

    z_vals = z.to_numpy()
    vol_ok_vals = vol_ok.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        valid = not math.isnan(zi) and vol_ok_vals[i]

        if position == 1:
            bars_in_pos += 1
            should_exit = (not valid) or (abs(zi) < z_exit) or (bars_in_pos >= max_hold)
            if should_exit:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            should_exit = (not valid) or (abs(zi) < z_exit) or (bars_in_pos >= max_hold)
            if should_exit:
                xs[i] = True
                position = 0
                bars_in_pos = 0
        else:
            if valid:
                if zi < -z_entry:
                    el[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > z_entry:
                    es[i] = True
                    position = -1
                    bars_in_pos = 0

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short