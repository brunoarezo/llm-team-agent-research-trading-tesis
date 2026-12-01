import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lead_n": (2, 20, "int"),
    "vol_n": (10, 80, "int"),
    "z_in": (1.0, 3.0, "float"),
    "disp_cap": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _normalized_return(df, lead_n, vol_n):
    ret = df["close"].pct_change(lead_n)
    bar_ret = df["close"].pct_change(1)
    vol = bar_ret.rolling(vol_n).std()
    return ret / vol.replace(0.0, np.nan)


def _dispersion_ratio(df, disp_n):
    rng = (df["high"] - df["low"]) / df["close"].shift(1)
    disp = rng.rolling(disp_n).mean()
    disp_long = rng.rolling(disp_n * 5).mean()
    return disp / disp_long.replace(0.0, np.nan)


def indicators(df_a, df_b, lead_n, vol_n, z_in, disp_cap, hold_max):
    # df_a = gbpusd, df_b = gbpjpy
    norm_a = _normalized_return(df_a, lead_n, vol_n)
    norm_b = _normalized_return(df_b, lead_n, vol_n)

    diff = norm_b - norm_a

    disp_n = vol_n
    dispersion_b = _dispersion_ratio(df_b, disp_n)

    out = pd.DataFrame(index=df_a.index)
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["diff"] = diff
    out["dispersion_b"] = dispersion_b
    return out


def generate_signals(df_a, df_b, lead_n, vol_n, z_in, disp_cap, hold_max):
    ind = indicators(df_a, df_b, lead_n, vol_n, z_in, disp_cap, hold_max)
    diff = ind["diff"]
    dispersion_b = ind["dispersion_b"]

    valid = diff.notna() & dispersion_b.notna()

    z_out = 0.0

    raw_entries_long = valid & (diff < -z_in) & (dispersion_b <= disp_cap)
    raw_entries_short = valid & (diff > z_in) & (dispersion_b <= disp_cap)

    n = len(diff)
    entries_long = pd.Series(False, index=diff.index)
    exits_long = pd.Series(False, index=diff.index)
    entries_short = pd.Series(False, index=diff.index)
    exits_short = pd.Series(False, index=diff.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    diff_vals = diff.values
    long_signal = raw_entries_long.values
    short_signal = raw_entries_short.values
    valid_vals = valid.values

    for i in range(n):
        d = diff_vals[i]
        if position == 0:
            if not valid_vals[i]:
                continue
            if long_signal[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif short_signal[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            timed_out = bars_in_pos >= hold_max
            spread_expensive = valid_vals[i] and (d > -z_out)
            if spread_expensive or timed_out:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            timed_out = bars_in_pos >= hold_max
            spread_expensive = valid_vals[i] and (d < z_out)
            if spread_expensive or timed_out:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short