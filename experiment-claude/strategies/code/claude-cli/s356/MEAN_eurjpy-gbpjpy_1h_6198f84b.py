import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_len": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "vol_max": (1.0, 3.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _compute(df_a, df_b, z_len, vol_ma=20):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)

    mean = r.rolling(window=z_len, min_periods=z_len).mean().shift(1)
    std = r.rolling(window=z_len, min_periods=z_len).std().shift(1)

    z = (r - mean) / std

    std_ma = std.rolling(window=vol_ma, min_periods=vol_ma).mean()

    return r, mean, std, z, std_ma


def indicators(df_a, df_b, z_len, z_in, z_out, vol_max, hold_max):
    r, mean, std, z, std_ma = _compute(df_a, df_b, z_len)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = r
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    out["std_ma"] = std_ma
    out["vol_ratio"] = std / std_ma

    return out


def generate_signals(df_a, df_b, z_len, z_in, z_out, vol_max, hold_max):
    r, mean, std, z, std_ma = _compute(df_a, df_b, z_len)

    valid = z.notna() & std_ma.notna() & (std_ma > 0)
    vol_ok = valid & (std < vol_max * std_ma)

    cheap = valid & vol_ok & (z < -z_in)
    expensive = valid & vol_ok & (z > z_in)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    z_vals = z.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values
    valid_vals = valid.values

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_held = 0

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        vi = valid_vals[i]

        if position == 0:
            if cheap_vals[i]:
                position = 1
                bars_held = 0
                el[i] = True
            elif expensive_vals[i]:
                position = -1
                bars_held = 0
                es[i] = True
        elif position == 1:
            bars_held += 1
            do_exit = False
            if vi:
                if zi > -z_out:
                    do_exit = True
                elif zi > z_in + (z_in - z_out) and zi > 0:
                    pass
                if zi > z_in:
                    do_exit = True
            if bars_held >= hold_max:
                do_exit = True
            if do_exit:
                xl[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            do_exit = False
            if vi:
                if zi < z_out:
                    do_exit = True
                if zi < -z_in:
                    do_exit = True
            if bars_held >= hold_max:
                do_exit = True
            if do_exit:
                xs[i] = True
                position = 0
                bars_held = 0

    entries_long = pd.Series(el, index=df_a.index)
    exits_long = pd.Series(xl, index=df_a.index)
    entries_short = pd.Series(es, index=df_a.index)
    exits_short = pd.Series(xs, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short