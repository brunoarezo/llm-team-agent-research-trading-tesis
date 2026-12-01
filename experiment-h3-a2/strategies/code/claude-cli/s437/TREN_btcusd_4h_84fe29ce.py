import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_window": (8, 80, "int"),
    "vol_window": (20, 200, "int"),
    "z_thresh": (0.05, 2.0, "float"),
    "hold_bars": (8, 100, "int"),
}


def indicators(df, mom_window, vol_window, z_thresh, hold_bars):
    close = df["close"]

    log_close = np.log(close)
    log_ret = log_close.diff()

    r = log_close - log_close.shift(mom_window)
    sigma_bar = log_ret.rolling(window=vol_window, min_periods=vol_window).std()
    sigma = sigma_bar * np.sqrt(mom_window)

    z = r / sigma.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["r"] = r
    out["sigma_bar"] = sigma_bar
    out["sigma"] = sigma
    out["z"] = z
    return out


def generate_signals(df, mom_window, vol_window, z_thresh, hold_bars):
    ind = indicators(df, mom_window, vol_window, z_thresh, hold_bars)
    z = ind["z"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        valid = not np.isnan(zi)

        if in_position:
            bars_since_entry += 1
            exit_now = False
            if bars_since_entry >= hold_bars:
                exit_now = True
            elif valid and zi < 0.0:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0
            continue

        if valid and zi >= z_thresh:
            entries.iloc[i] = True
            in_position = True
            bars_since_entry = 0

    return entries, exits