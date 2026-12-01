import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "k": (2, 12, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.0, 2.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_vol, k, z_entry, z_exit, hold_max):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))
    sigma = log_ret.rolling(window=n_vol, min_periods=n_vol).std()

    ret_k = np.log(close / close.shift(k))
    z = ret_k / (sigma * np.sqrt(k))

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sigma"] = sigma
    out["ret_k"] = ret_k
    out["z"] = z
    return out


def generate_signals(df, n_vol, k, z_entry, z_exit, hold_max):
    ind = indicators(df, n_vol, k, z_entry, z_exit, hold_max)
    z = ind["z"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    z_vals = z.to_numpy()
    valid = ~np.isnan(z_vals)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            recomposed = valid[i] and (z_vals[i] > -z_exit)
            timed_out = bars_in_trade >= hold_max
            if recomposed or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if valid[i] and z_vals[i] < -z_entry:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits