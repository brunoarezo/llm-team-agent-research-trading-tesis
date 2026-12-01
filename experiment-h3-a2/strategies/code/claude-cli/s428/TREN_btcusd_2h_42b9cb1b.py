import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "fast_lookback": (5, 40, "int"),
    "slow_lookback": (50, 220, "int"),
    "min_sigma": (0.0, 1.5, "float"),
    "max_hold": (10, 150, "int"),
}


def indicators(df, fast_lookback, slow_lookback, min_sigma, max_hold):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    fast_mom = log_ret.rolling(fast_lookback).sum()
    slow_mom = log_ret.rolling(slow_lookback).sum()

    fast_std = log_ret.rolling(fast_lookback).std(ddof=0)
    sigma_threshold = min_sigma * fast_std * math.sqrt(fast_lookback)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["fast_mom"] = fast_mom
    out["slow_mom"] = slow_mom
    out["fast_std"] = fast_std
    out["sigma_threshold"] = sigma_threshold
    return out


def generate_signals(df, fast_lookback, slow_lookback, min_sigma, max_hold):
    ind = indicators(df, fast_lookback, slow_lookback, min_sigma, max_hold)

    fast_mom = ind["fast_mom"]
    slow_mom = ind["slow_mom"]
    sigma_threshold = ind["sigma_threshold"]

    valid = fast_mom.notna() & slow_mom.notna()

    fast_positive = fast_mom > 0
    slow_positive = slow_mom > 0
    exceeds_sigma = fast_mom > sigma_threshold

    entry_condition = valid & fast_positive & slow_positive & exceeds_sigma

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entry_cond_arr = entry_condition.to_numpy()
    fast_positive_arr = fast_positive.to_numpy()
    slow_positive_arr = slow_positive.to_numpy()
    valid_arr = valid.to_numpy()

    for i in range(n):
        if not in_position:
            if entry_cond_arr[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            fast_turned_non_positive = valid_arr[i] and not fast_positive_arr[i]
            slow_turned_negative = valid_arr[i] and not slow_positive_arr[i]
            hold_exceeded = bars_in_position >= max_hold

            if fast_turned_non_positive or slow_turned_negative or hold_exceeded:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits