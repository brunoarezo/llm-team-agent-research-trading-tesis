import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "disloc_n": (3, 12, "int"),
    "vol_n": (100, 400, "int"),
    "z_in": (0.5, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (6, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df_a, df_b, disloc_n, vol_n, z_in, z_out, hold_max):
    disloc_n = int(disloc_n)
    vol_n = int(vol_n)
    hold_max = int(hold_max)

    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    r_a = np.log(a["close"]).diff()
    r_b = np.log(b["close"]).diff()

    # dislocation: cumulative differential return over the last disloc_n bars
    diff_ret = r_a - r_b
    d = diff_ret.rolling(disloc_n, min_periods=disloc_n).sum()

    # rolling volatility of the single-bar differential return
    sigma = diff_ret.rolling(vol_n, min_periods=vol_n).std()
    sigma_safe = sigma.replace(0.0, np.nan)

    z = d / sigma_safe

    # joint true range activity measure, compared to its own rolling median
    tr_a = _true_range(a)
    tr_b = _true_range(b)
    joint_tr = (tr_a + tr_b) / 2.0
    joint_tr_avg = joint_tr.rolling(disloc_n, min_periods=disloc_n).mean()
    joint_tr_median = joint_tr.rolling(vol_n, min_periods=vol_n).median()

    high_activity = joint_tr_avg > joint_tr_median

    out = pd.DataFrame(index=idx)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["sigma"] = sigma
    out["z"] = z
    out["joint_tr_avg"] = joint_tr_avg
    out["joint_tr_median"] = joint_tr_median
    out["high_activity"] = high_activity
    out["z_in_thresh"] = float(z_in)
    out["z_out_thresh"] = float(z_out)

    return out


def generate_signals(df_a, df_b, disloc_n, vol_n, z_in, z_out, hold_max):
    disloc_n = int(disloc_n)
    vol_n = int(vol_n)
    hold_max = int(hold_max)

    ind = indicators(df_a, df_b, disloc_n, vol_n, z_in, z_out, hold_max)
    idx = ind.index
    n = len(idx)

    d = ind["d"].to_numpy(copy=True)
    z = ind["z"].to_numpy(copy=True)
    high_activity = ind["high_activity"].to_numpy(copy=True)
    sigma = ind["sigma"].to_numpy(copy=True)

    valid = (~np.isnan(z)) & (~np.isnan(sigma)) & (sigma > 0)
    activity_ok = np.where(np.isnan(high_activity.astype(float)) if high_activity.dtype != bool else False, False, high_activity.astype(bool))

    long_in_raw = valid & activity_ok & (z < -float(z_in))
    short_in_raw = valid & activity_ok & (z > float(z_in))

    entries_long = [False] * n
    exits_long = [False] * n
    entries_short = [False] * n
    exits_short = [False] * n

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_trade = 0

    for i in range(n):
        d_i = d[i]
        d_valid = not math.isnan(d_i) if d_i == d_i else False
        d_valid = not (d_i != d_i)
        sigma_i = sigma[i]
        sigma_valid = not (sigma_i != sigma_i) and sigma_i > 0

        if position == 0:
            if long_in_raw[i]:
                entries_long[i] = True
                position = 1
                bars_in_trade = 0
            elif short_in_raw[i]:
                entries_short[i] = True
                position = -1
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            converged = False
            if d_valid and sigma_valid:
                converged = abs(d_i) < float(z_out) * sigma_i
            timed_out = bars_in_trade >= hold_max

            if position == 1 and (converged or timed_out):
                exits_long[i] = True
                position = 0
                bars_in_trade = 0
            elif position == -1 and (converged or timed_out):
                exits_short[i] = True
                position = 0
                bars_in_trade = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short