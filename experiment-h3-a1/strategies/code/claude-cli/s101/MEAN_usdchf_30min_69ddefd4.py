import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ret": (3, 12, "int"),
    "n_vol": (20, 100, "int"),
    "entry_z": (1.0, 3.5, "float"),
    "exit_z": (0.0, 2.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_ret, n_vol, entry_z, exit_z, hold_max):
    close = df["close"]

    log_ret_1 = np.log(close / close.shift(1))
    cum_ret = np.log(close / close.shift(n_ret))

    vol = log_ret_1.rolling(n_vol, min_periods=n_vol).std() * np.sqrt(n_ret)

    zscore = cum_ret / vol.replace(0, np.nan)

    rolling_min = close.rolling(n_ret, min_periods=n_ret).min()
    is_min_bar = close <= rolling_min

    out = pd.DataFrame(index=df.index)
    out["cum_ret"] = cum_ret
    out["vol"] = vol
    out["zscore"] = zscore
    out["rolling_min"] = rolling_min
    out["is_min_bar"] = is_min_bar

    return out


def generate_signals(df, n_ret, n_vol, entry_z, exit_z, hold_max):
    ind = indicators(df, n_ret, n_vol, entry_z, exit_z, hold_max)
    zscore = ind["zscore"]
    is_min_bar = ind["is_min_bar"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    z_vals = zscore.values
    min_flags = is_min_bar.values

    for i in range(n):
        z = z_vals[i]
        mflag = min_flags[i]

        if in_position:
            bars_held += 1
            valid_z = not np.isnan(z)
            should_exit = (valid_z and z > -exit_z) or (bars_held >= hold_max)
            if should_exit:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if not np.isnan(z) and not pd.isna(mflag):
                if z < -entry_z and not bool(mflag):
                    entries.iloc[i] = True
                    in_position = True
                    bars_held = 0

    return entries, exits