import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (24, 192, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "drop_lookback": (4, 48, "int"),
    "drop_k": (0.5, 3.0, "float"),
    "hold_max": (12, 240, "int"),
}

_Z_EXIT_FRAC = 0.4
_Z_STOP_MULT = 1.6


def indicators(df_a, df_b, z_n, z_entry, drop_lookback, drop_k, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)

    s_mean = s.rolling(z_n, min_periods=z_n).mean()
    s_std = s.rolling(z_n, min_periods=z_n).std()
    z = (s - s_mean) / s_std
    z = z.shift(1)

    ds = s.diff()
    ds_std = ds.rolling(z_n, min_periods=z_n).std()

    s_lag = s.shift(drop_lookback)
    drop_threshold = s_lag - drop_k * ds_std.shift(drop_lookback)
    fast_drop_down = (s < drop_threshold)

    s_rise_threshold = s_lag + drop_k * ds_std.shift(drop_lookback)
    fast_rise_up = (s > s_rise_threshold)

    fast_drop_down = fast_drop_down.shift(1).fillna(False)
    fast_rise_up = fast_rise_up.shift(1).fillna(False)

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["s_mean"] = s_mean
    out["s_std"] = s_std
    out["z"] = z
    out["ds_std"] = ds_std
    out["fast_drop_down"] = fast_drop_down
    out["fast_rise_up"] = fast_rise_up

    return out


def generate_signals(df_a, df_b, z_n, z_entry, drop_lookback, drop_k, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entry, drop_lookback, drop_k, hold_max)

    z = ind["z"]
    fast_drop_down = ind["fast_drop_down"]
    fast_rise_up = ind["fast_rise_up"]

    z_exit = z_entry * _Z_EXIT_FRAC
    z_stop = z_entry * _Z_STOP_MULT

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    fdd_vals = fast_drop_down.to_numpy()
    fru_vals = fast_rise_up.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        zv = z_vals[i]
        if np.isnan(zv):
            continue

        if position == 0:
            if zv < -z_entry and fdd_vals[i]:
                position = 1
                bars_in_pos = 0
                el[i] = True
            elif zv > z_entry and fru_vals[i]:
                position = -1
                bars_in_pos = 0
                es[i] = True
        elif position == 1:
            bars_in_pos += 1
            if zv > -z_exit or zv < -z_stop or bars_in_pos >= hold_max:
                position = 0
                bars_in_pos = 0
                xl[i] = True
        elif position == -1:
            bars_in_pos += 1
            if zv < z_exit or zv > z_stop or bars_in_pos >= hold_max:
                position = 0
                bars_in_pos = 0
                xs[i] = True

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short