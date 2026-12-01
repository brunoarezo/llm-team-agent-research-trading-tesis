import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ret": (3, 30, "int"),
    "lookback": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (10, 300, "int"),
}


def _spread_zscore(df_a, df_b, n_ret, lookback):
    ret_a = df_a["close"].pct_change(n_ret)
    ret_b = df_b["close"].pct_change(n_ret)

    spread = ret_a - (-ret_b)

    spread_mean = spread.rolling(lookback).mean().shift(1)
    spread_std = spread.rolling(lookback).std().shift(1)
    spread_shifted = spread.shift(1)

    z = (spread_shifted - spread_mean) / spread_std.replace(0, np.nan)

    return spread, spread_mean, spread_std, z


def indicators(df_a, df_b, n_ret, lookback, z_in, z_out, hold_max):
    spread, spread_mean, spread_std, z = _spread_zscore(df_a, df_b, n_ret, lookback)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = df_a["close"].pct_change(n_ret)
    out["ret_b_inv"] = -df_b["close"].pct_change(n_ret)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, n_ret, lookback, z_in, z_out, hold_max):
    _, _, _, z = _spread_zscore(df_a, df_b, n_ret, lookback)

    valid = z.notna()

    long_entry_raw = valid & (z < -z_in)
    short_entry_raw = valid & (z > z_in)
    exit_signal_raw = valid & (z.abs() < z_out)
    stop_signal_raw = valid & (z.abs() > (z_in + z_out + 1.0))

    n = len(z)
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    long_e = long_entry_raw.to_numpy()
    short_e = short_entry_raw.to_numpy()
    exit_s = exit_signal_raw.to_numpy()
    stop_s = stop_signal_raw.to_numpy()

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    for i in range(n):
        if position == 0:
            if long_e[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif short_e[i]:
                es[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if exit_s[i] or stop_s[i] or bars_in_pos >= hold_max:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_s[i] or stop_s[i] or bars_in_pos >= hold_max:
                xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short