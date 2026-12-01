import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (15, 200, "int"),
    "vol_window": (20, 260, "int"),
    "entry_z": (0.15, 2.0, "float"),
    "max_hold": (10, 140, "int"),
}


def indicators(df, lookback, vol_window, entry_z, max_hold):
    close = df["close"]
    log_close = np.log(close)

    r = log_close - log_close.shift(lookback)

    log_ret = log_close.diff()
    sigma = log_ret.rolling(window=vol_window, min_periods=vol_window).std()
    sigma_scaled = sigma * np.sqrt(lookback)

    m = r / sigma_scaled.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["log_return"] = r
    out["sigma_scaled"] = sigma_scaled
    out["momentum_z"] = m

    return out


def generate_signals(df, lookback, vol_window, entry_z, max_hold):
    ind = indicators(df, lookback, vol_window, entry_z, max_hold)
    m = ind["momentum_z"]

    m_prev = m.shift(1)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    m_vals = m.values
    m_prev_vals = m_prev.values
    n = len(df)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        cur = m_vals[i]
        prev = m_prev_vals[i]

        if not in_position:
            if (
                not np.isnan(cur)
                and not np.isnan(prev)
                and cur > entry_z
                and prev <= entry_z
            ):
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            cross_below_zero = (not np.isnan(cur)) and cur < 0.0
            hold_exceeded = bars_held >= max_hold

            if cross_below_zero or hold_exceeded:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits