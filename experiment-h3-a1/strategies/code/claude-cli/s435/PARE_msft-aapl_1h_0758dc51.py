import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_window": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.0, "float"),
    "div_bars": (3, 25, "int"),
    "frac_recent": (0.3, 0.9, "float"),
}


def _common_log_spread(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    r = np.log(close_a / close_b)
    return r, idx


def indicators(df_a, df_b, ma_window, z_in, z_out, div_bars, frac_recent):
    r, idx = _common_log_spread(df_a, df_b)

    m = r.rolling(window=ma_window, min_periods=ma_window).mean()
    s = r.rolling(window=ma_window, min_periods=ma_window).std(ddof=0)
    z = (r - m) / s

    d = r - r.shift(div_bars)
    dev = r - m
    abs_dev = dev.abs()
    abs_d = d.abs()

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["m"] = m
    out["s"] = s
    out["z"] = z
    out["d"] = d
    out["dev"] = dev
    out["abs_dev"] = abs_dev
    out["abs_d"] = abs_d
    out["frac_recent_ratio"] = abs_d / abs_dev.replace(0, np.nan)

    return out


def generate_signals(df_a, df_b, ma_window, z_in, z_out, div_bars, frac_recent):
    ind = indicators(df_a, df_b, ma_window, z_in, z_out, div_bars, frac_recent)

    z = ind["z"]
    d = ind["d"]
    abs_d = ind["abs_d"]
    abs_dev = ind["abs_dev"]

    valid = z.notna() & d.notna() & abs_dev.notna()

    recent_flow = abs_d > (frac_recent * abs_dev)

    cheap = valid & (z < -z_in) & (d < 0) & recent_flow
    expensive = valid & (z > z_in) & (d > 0) & recent_flow

    long_entries = cheap
    short_entries = expensive & (~cheap)

    exit_cond = valid & (z.abs() < z_out)

    long_exits = exit_cond
    short_exits = exit_cond

    long_entries = long_entries.fillna(False)
    short_entries = short_entries.fillna(False)
    long_exits = long_exits.fillna(False)
    short_exits = short_exits.fillna(False)

    return long_entries, long_exits, short_entries, short_exits