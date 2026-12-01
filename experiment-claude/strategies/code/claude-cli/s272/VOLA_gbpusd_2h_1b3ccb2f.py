import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 40, "int"),
    "comp_pct": (10.0, 35.0, "float"),
    "exp_pct": (65.0, 90.0, "float"),
    "trend_n": (10, 60, "int"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, vol_n, comp_pct, exp_pct, trend_n, hold_max):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    rr = log_ret.rolling(vol_n).std()

    comp_thresh = rr.rolling(500, min_periods=vol_n * 2).quantile(comp_pct / 100.0)
    exp_thresh = rr.rolling(500, min_periods=vol_n * 2).quantile(exp_pct / 100.0)

    trend_ma = close.rolling(trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rr"] = rr
    out["comp_thresh"] = comp_thresh
    out["exp_thresh"] = exp_thresh
    out["trend_ma"] = trend_ma
    return out


def generate_signals(df, vol_n, comp_pct, exp_pct, trend_n, hold_max):
    ind = indicators(df, vol_n, comp_pct, exp_pct, trend_n, hold_max)
    close = df["close"]

    rr = ind["rr"]
    comp_thresh = ind["comp_thresh"]
    exp_thresh = ind["exp_thresh"]
    trend_ma = ind["trend_ma"]

    valid = rr.notna() & comp_thresh.notna() & exp_thresh.notna() & trend_ma.notna()

    is_compressed = valid & (rr < comp_thresh)
    is_uptrend = close > trend_ma

    entries = valid & is_compressed & is_uptrend

    is_expanded = valid & (rr > exp_thresh)

    n = len(df)
    entries_arr = entries.to_numpy()
    expanded_arr = is_expanded.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if expanded_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits