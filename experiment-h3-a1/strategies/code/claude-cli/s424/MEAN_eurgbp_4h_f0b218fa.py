import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_window": (10, 120, "int"),
    "entry_z": (0.5, 3.5, "float"),
    "exit_z": (0.0, 1.0, "float"),
    "max_hold": (5, 50, "int"),
    "vol_cap": (1.0, 5.0, "float"),
}


def indicators(df, ma_window, entry_z, exit_z, max_hold, vol_cap):
    close = df["close"]

    ma = close.rolling(ma_window, min_periods=ma_window).mean()
    sd = close.rolling(ma_window, min_periods=ma_window).std(ddof=0)
    sd_safe = sd.replace(0, np.nan)
    zscore = (close - ma) / sd_safe

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(20, min_periods=20).std(ddof=0)
    vol_median = realized_vol.rolling(250, min_periods=250).median()
    vol_ratio = realized_vol / vol_median.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["zscore"] = zscore
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, ma_window, entry_z, exit_z, max_hold, vol_cap):
    ind = indicators(df, ma_window, entry_z, exit_z, max_hold, vol_cap)
    zscore = ind["zscore"]
    vol_ratio = ind["vol_ratio"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid = zscore.notna() & vol_ratio.notna()

    in_position = False
    bars_held = 0

    z_vals = zscore.values
    vr_vals = vol_ratio.values
    valid_vals = valid.values

    for i in range(n):
        if in_position:
            bars_held += 1
            should_exit = False
            if valid_vals[i] and z_vals[i] > -exit_z:
                should_exit = True
            elif bars_held >= max_hold:
                should_exit = True
            if should_exit:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if valid_vals[i] and z_vals[i] < -entry_z and vr_vals[i] <= vol_cap:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits