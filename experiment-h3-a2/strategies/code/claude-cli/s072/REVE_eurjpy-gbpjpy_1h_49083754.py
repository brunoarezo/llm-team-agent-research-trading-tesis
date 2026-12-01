import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "acc_n": (4, 40, "int"),
    "entry_z": (1.0, 4.0, "float"),
    "exit_stop": (3.0, 8.0, "float"),
    "hold_max": (12, 120, "int"),
}


def _norm_returns(df, vol_n):
    ret = np.log(df["close"]).diff()
    vol = ret.rolling(vol_n).std()
    ret_norm = ret / vol
    return ret, vol, ret_norm


def indicators(df_a, df_b, vol_n, acc_n, entry_z, exit_stop, hold_max):
    ret_a, vol_a, ret_norm_a = _norm_returns(df_a, vol_n)
    ret_b, vol_b, ret_norm_b = _norm_returns(df_b, vol_n)

    diff_norm = ret_norm_a - ret_norm_b
    d = diff_norm.rolling(acc_n).sum()

    joint_vol = (vol_a + vol_b) / 2.0
    vol_rank = joint_vol.rolling(500, min_periods=50).rank(pct=True)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["ret_norm_a"] = ret_norm_a
    out["ret_norm_b"] = ret_norm_b
    out["d"] = d
    out["joint_vol"] = joint_vol
    out["vol_rank"] = vol_rank
    return out


def generate_signals(df_a, df_b, vol_n, acc_n, entry_z, exit_stop, hold_max):
    ind = indicators(df_a, df_b, vol_n, acc_n, entry_z, exit_stop, hold_max)
    d = ind["d"]
    vol_rank = ind["vol_rank"]

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    pct_vol_thresh = 0.5  # solo operar en regimen de volatilidad conjunta relativamente baja

    d_vals = d.values
    vol_rank_vals = vol_rank.values

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        dv = d_vals[i]
        vr = vol_rank_vals[i]

        if np.isnan(dv):
            continue

        if position == 0:
            low_vol_ok = (not np.isnan(vr)) and (vr <= pct_vol_thresh)
            if low_vol_ok and dv <= -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif low_vol_ok and dv >= entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            crossed_zero = dv >= 0
            blown_stop = dv <= -exit_stop
            timed_out = bars_in_pos >= hold_max
            if crossed_zero or blown_stop or timed_out:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            crossed_zero = dv <= 0
            blown_stop = dv >= exit_stop
            timed_out = bars_in_pos >= hold_max
            if crossed_zero or blown_stop or timed_out:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short