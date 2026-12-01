import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_window": (15, 100, "int"),
    "ratio_thr": (1.1, 2.5, "float"),
    "exit_ratio": (0.8, 1.3, "float"),
    "confirm_bars": (1, 4, "int"),
    "hold_bars": (4, 35, "int"),
}


def indicators(df, vol_window, ratio_thr, exit_ratio, confirm_bars, hold_bars):
    close = df["close"]
    r = np.log(close / close.shift(1))

    r_down = r.where(r < 0, 0.0)
    r_up = r.where(r > 0, 0.0)

    down_var = (r_down ** 2).rolling(vol_window).mean()
    up_var = (r_up ** 2).rolling(vol_window).mean()

    down = np.sqrt(down_var)
    up = np.sqrt(up_var)

    eps = 1e-12
    skew_ratio = down / (up + eps)

    rising = close > close.shift(1)
    rising_count = rising.rolling(confirm_bars).sum()
    confirmed_up = rising_count >= confirm_bars

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = r
    out["down_vol"] = down
    out["up_vol"] = up
    out["skew_ratio"] = skew_ratio
    out["confirmed_up"] = confirmed_up

    return out


def generate_signals(df, vol_window, ratio_thr, exit_ratio, confirm_bars, hold_bars):
    ind = indicators(df, vol_window, ratio_thr, exit_ratio, confirm_bars, hold_bars)
    skew_ratio = ind["skew_ratio"]
    confirmed_up = ind["confirmed_up"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_cond = (skew_ratio >= ratio_thr) & confirmed_up
    entry_cond = entry_cond.fillna(False)

    in_position = False
    bars_since_entry = 0

    sr_vals = skew_ratio.values
    ec_vals = entry_cond.values

    for i in range(n):
        if not in_position:
            if ec_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            sr = sr_vals[i]
            exit_now = False
            if not np.isnan(sr) and sr <= exit_ratio:
                exit_now = True
            if bars_since_entry >= hold_bars:
                exit_now = True
            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0

    return entries, exits