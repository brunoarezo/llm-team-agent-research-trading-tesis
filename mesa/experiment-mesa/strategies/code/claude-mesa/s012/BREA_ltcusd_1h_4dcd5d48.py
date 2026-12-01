import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_sig": (48, 240, "int"),
    "k_up": (1.5, 3.5, "float"),
    "m_exit": (12, 48, "int"),
}


def indicators(df, w_sig, k_up, m_exit):
    close = df["close"]
    open_ = df["open"]

    r = close / close.shift(1) - 1.0

    sigma = r.rolling(window=w_sig, min_periods=w_sig).std()
    sigma_lag = sigma.shift(1)

    threshold = k_up * sigma_lag

    is_green = close > open_

    exit_floor = close.rolling(window=m_exit, min_periods=m_exit).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["sigma_lag"] = sigma_lag
    out["threshold"] = threshold
    out["is_green"] = is_green
    out["exit_floor"] = exit_floor
    return out


def generate_signals(df, w_sig, k_up, m_exit):
    ind = indicators(df, w_sig, k_up, m_exit)

    r = ind["r"]
    sigma_lag = ind["sigma_lag"]
    is_green = ind["is_green"]
    exit_floor = ind["exit_floor"]

    is_midnight = df.index.hour == 0

    valid_sigma = sigma_lag > 0

    entries_raw = (r >= k_up * sigma_lag) & is_green & valid_sigma & (~is_midnight)
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    max_hold = 3 * m_exit

    in_position = False
    entry_idx = -1
    close_vals = df["close"].values
    floor_vals = exit_floor.values
    entries_raw_vals = entries_raw.values
    midnight_vals = is_midnight

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            held = i - entry_idx
            floor_val = floor_vals[i]
            breach = (not np.isnan(floor_val)) and (close_vals[i] < floor_val)
            time_stop = held >= max_hold

            if breach or time_stop:
                if midnight_vals[i]:
                    continue
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits