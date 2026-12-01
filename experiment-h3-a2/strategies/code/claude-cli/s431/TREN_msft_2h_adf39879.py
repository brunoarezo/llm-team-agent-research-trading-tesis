import numpy as np
import pandas as pd

PARAM_SPACE = {
    "mom_len": (4, 40, "int"),
    "vol_len": (20, 180, "int"),
    "entry_thresh": (0.2, 1.6, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, mom_len, vol_len, entry_thresh, hold_max):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(window=vol_len, min_periods=vol_len).std()

    raw_mom = close / close.shift(mom_len) - 1.0
    denom = vol * np.sqrt(mom_len)
    denom = denom.replace(0.0, np.nan)

    mom = raw_mom / denom

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol"] = vol
    out["raw_mom"] = raw_mom
    out["mom"] = mom
    return out


def generate_signals(df, mom_len, vol_len, entry_thresh, hold_max):
    ind = indicators(df, mom_len, vol_len, entry_thresh, hold_max)
    mom = ind["mom"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    mom_vals = mom.values

    for i in range(n):
        m = mom_vals[i]

        if in_position:
            bars_in_pos += 1
            should_exit = False
            if not np.isnan(m) and m < 0.0:
                should_exit = True
            if bars_in_pos >= hold_max:
                should_exit = True
            if should_exit:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if not np.isnan(m) and m > entry_thresh:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0

    return entries, exits