import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (2, 12, "int"),
    "lookback": (20, 120, "int"),
    "z_in": (1.0, 3.0, "float"),
    "vol_max": (1.2, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, k, lookback, z_in, vol_max, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a).diff()
    ret_b = np.log(close_b).diff()

    innov_a = ret_a.rolling(k).sum()
    innov_b = ret_b.rolling(k).sum()

    d = innov_a - innov_b
    d_std = d.rolling(lookback).std()
    z = d / d_std

    vol_median = d_std.rolling(4 * lookback).median()
    vol_ratio = d_std / vol_median
    regime_ok = vol_ratio <= vol_max

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["d"] = d
    out["d_std"] = d_std
    out["z"] = z
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio
    out["regime_ok"] = regime_ok
    return out


def generate_signals(df_a, df_b, k, lookback, z_in, vol_max, hold_max):
    ind = indicators(df_a, df_b, k, lookback, z_in, vol_max, hold_max)
    z = ind["z"]
    regime_ok = ind["regime_ok"]

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.values
    regime_vals = regime_ok.values

    position = 0  # 0 flat, 1 largo spread, -1 corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ok = regime_vals[i]

        if position == 0:
            if not np.isnan(zi) and ok:
                if zi < -z_in:
                    position = 1
                    bars_in_pos = 0
                    entries_long.iloc[i] = True
                elif zi > z_in:
                    position = -1
                    bars_in_pos = 0
                    entries_short.iloc[i] = True
        else:
            bars_in_pos += 1
            if position == 1:
                exit_now = (not np.isnan(zi) and zi >= 0.0) or (bars_in_pos >= hold_max)
                if exit_now:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                exit_now = (not np.isnan(zi) and zi <= 0.0) or (bars_in_pos >= hold_max)
                if exit_now:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short