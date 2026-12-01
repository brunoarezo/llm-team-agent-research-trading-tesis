import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "anchor_n": (60, 400, "int"),
    "vol_n": (10, 100, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def _core(df_a, df_b, anchor_n, vol_n, z_entry, z_exit, hold_max):
    # df_a = usdcad, df_b = audusd
    cadusd = 1.0 / df_a["close"]
    audusd = df_b["close"]

    ratio = cadusd / audusd
    log_ratio = np.log(ratio)

    anchor = ratio.rolling(anchor_n, min_periods=anchor_n).mean()
    log_anchor = np.log(anchor)

    d = log_ratio - log_anchor
    sigma = d.rolling(vol_n, min_periods=vol_n).std()

    z = d / sigma

    return ratio, d, sigma, z


def indicators(df_a, df_b, anchor_n, vol_n, z_entry, z_exit, hold_max):
    ratio, d, sigma, z = _core(df_a, df_b, anchor_n, vol_n, z_entry, z_exit, hold_max)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["d"] = d
    out["sigma"] = sigma
    out["z"] = z
    out["z_entry_thresh"] = z_entry
    out["z_exit_thresh"] = z_exit
    return out


def generate_signals(df_a, df_b, anchor_n, vol_n, z_entry, z_exit, hold_max):
    ratio, d, sigma, z = _core(df_a, df_b, anchor_n, vol_n, z_entry, z_exit, hold_max)

    valid = z.notna()

    cheap = valid & (z < -z_entry)   # spread barato -> largo (comprar cadusd/corto usdcad, vender audusd)
    expensive = valid & (z > z_entry)  # spread caro -> corto

    exit_zone = valid & (z.abs() < z_exit)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    cheap_arr = cheap.to_numpy()
    expensive_arr = expensive.to_numpy()
    exit_arr = exit_zone.to_numpy()
    valid_arr = valid.to_numpy()

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_arr[i]:
            continue

        if position == 0:
            if cheap_arr[i]:
                position = 1
                bars_in_pos = 0
                el[i] = True
            elif expensive_arr[i]:
                position = -1
                bars_in_pos = 0
                es[i] = True
        elif position == 1:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= hold_max:
                position = 0
                bars_in_pos = 0
                xl[i] = True
        elif position == -1:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= hold_max:
                position = 0
                bars_in_pos = 0
                xs[i] = True

    entries_long = pd.Series(el, index=df_a.index)
    exits_long = pd.Series(xl, index=df_a.index)
    entries_short = pd.Series(es, index=df_a.index)
    exits_short = pd.Series(xs, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short