import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 40, "int"),
    "vol_window": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def _zscore_momentum(df, lookback, vol_window):
    ret1 = df["close"].pct_change()
    cum_ret = df["close"].pct_change(periods=lookback)
    vol = ret1.rolling(vol_window).std()
    z = cum_ret / vol
    return z, vol


def indicators(df_a, df_b, lookback, vol_window, z_entry, z_exit, hold_max):
    z_a, vol_a = _zscore_momentum(df_a, lookback, vol_window)
    z_b, vol_b = _zscore_momentum(df_b, lookback, vol_window)

    z_a, z_b = z_a.align(z_b, join="outer")
    vol_a = vol_a.reindex(z_a.index)
    vol_b = vol_b.reindex(z_b.index)

    diff = z_a - z_b
    joint_vol = (vol_a + vol_b) / 2.0
    joint_vol_median = joint_vol.rolling(vol_window).median()

    out = pd.DataFrame(index=z_a.index)
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["diff"] = diff
    out["joint_vol"] = joint_vol
    out["joint_vol_median"] = joint_vol_median
    out["vol_ok"] = joint_vol > joint_vol_median
    return out


def generate_signals(df_a, df_b, lookback, vol_window, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback, vol_window, z_entry, z_exit, hold_max)
    diff = ind["diff"]
    vol_ok = ind["vol_ok"].fillna(False)

    valid = diff.notna()

    raw_long_entry = (diff < -z_entry) & vol_ok & valid
    raw_short_entry = (diff > z_entry) & vol_ok & valid
    exit_cond = (diff.abs() < z_exit) & valid

    n = len(diff)
    idx = diff.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    raw_long_arr = raw_long_entry.to_numpy()
    raw_short_arr = raw_short_entry.to_numpy()
    exit_arr = exit_cond.to_numpy()
    valid_arr = valid.to_numpy()

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_arr[i]:
            continue

        if position == 0:
            if raw_long_arr[i] and not raw_short_arr[i]:
                el[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_arr[i] and not raw_long_arr[i]:
                es[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= hold_max:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= hold_max:
                xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short