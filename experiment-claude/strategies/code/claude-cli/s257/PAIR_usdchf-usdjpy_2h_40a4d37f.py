import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 150, "int"),
    "pct": (5.0, 30.0, "float"),
    "vol_lookback": (20, 150, "int"),
    "hold_max": (10, 80, "int"),
}


def _ret_acum(close, lookback):
    return close / close.shift(lookback) - 1.0


def indicators(df_a, df_b, lookback, pct, vol_lookback, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = _ret_acum(close_a, lookback)
    ret_b = _ret_acum(close_b, lookback)
    d = ret_a - ret_b

    low_thr = d.rolling(lookback).quantile(pct / 100.0)
    high_thr = d.rolling(lookback).quantile(1.0 - pct / 100.0)

    r_a = close_a.pct_change()
    r_b = close_b.pct_change()
    vol_joint = (r_a.rolling(vol_lookback).std() + r_b.rolling(vol_lookback).std())
    vol_median = vol_joint.rolling(vol_lookback).median()
    vol_active = vol_joint > vol_median

    out = pd.DataFrame(index=df_a.index)
    out["ret_acum_a"] = ret_a
    out["ret_acum_b"] = ret_b
    out["d"] = d
    out["low_thr"] = low_thr
    out["high_thr"] = high_thr
    out["vol_joint"] = vol_joint
    out["vol_median"] = vol_median
    out["vol_active"] = vol_active
    return out


def generate_signals(df_a, df_b, lookback, pct, vol_lookback, hold_max):
    ind = indicators(df_a, df_b, lookback, pct, vol_lookback, hold_max)
    d = ind["d"]
    low_thr = ind["low_thr"]
    high_thr = ind["high_thr"]
    vol_active = ind["vol_active"]

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    d_vals = d.values
    low_vals = low_thr.values
    high_vals = high_thr.values
    vol_vals = vol_active.values

    valid = (~pd.isna(d_vals)) & (~pd.isna(low_vals)) & (~pd.isna(high_vals))

    prev_sign = 0.0

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid[i]:
            prev_sign = 0.0
            if position != 0:
                bars_in_pos += 1
            continue

        curr = d_vals[i]
        cross_zero = False
        if not np.isnan(prev_sign):
            if prev_sign < 0 and curr >= 0:
                cross_zero = True
            elif prev_sign > 0 and curr <= 0:
                cross_zero = True

        if position == 1:
            bars_in_pos += 1
            if cross_zero or bars_in_pos >= hold_max:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if cross_zero or bars_in_pos >= hold_max:
                xs[i] = True
                position = 0
                bars_in_pos = 0

        if position == 0:
            if bool(vol_vals[i]):
                if curr < low_vals[i]:
                    el[i] = True
                    position = 1
                    bars_in_pos = 0
                elif curr > high_vals[i]:
                    es[i] = True
                    position = -1
                    bars_in_pos = 0

        prev_sign = curr

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short