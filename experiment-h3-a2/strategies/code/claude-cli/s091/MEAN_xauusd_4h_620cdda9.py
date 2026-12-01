import pandas as pd
import numpy as np

PARAM_SPACE = {
    "bb_n": (10, 50, "int"),
    "bb_k": (1.0, 3.0, "float"),
    "ret_n": (3, 15, "int"),
    "sma_len": (100, 300, "int"),
    "max_hold": (5, 40, "int"),
}


def indicators(df, bb_n, bb_k, ret_n, sma_len, max_hold):
    close = df["close"]

    mid = close.rolling(bb_n, min_periods=bb_n).mean()
    std = close.rolling(bb_n, min_periods=bb_n).std(ddof=0)
    lower = mid - bb_k * std
    upper = mid + bb_k * std

    cum_ret = close.pct_change(ret_n)
    sma_trend = close.rolling(sma_len, min_periods=sma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["bb_mid"] = mid
    out["bb_lower"] = lower
    out["bb_upper"] = upper
    out["cum_ret"] = cum_ret
    out["sma_trend"] = sma_trend
    return out


def generate_signals(df, bb_n, bb_k, ret_n, sma_len, max_hold):
    ind = indicators(df, bb_n, bb_k, ret_n, sma_len, max_hold)
    close = df["close"]

    raw_entry = (
        (close < ind["bb_lower"])
        & (ind["cum_ret"] < 0)
        & (close > ind["sma_trend"])
    ).fillna(False)

    exit_level = ind["bb_mid"]

    n = len(df)
    close_vals = close.values
    exit_level_vals = exit_level.values
    raw_entry_vals = raw_entry.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            level = exit_level_vals[i]
            hit_target = (not np.isnan(level)) and (close_vals[i] > level)
            hit_hold = bars_in_position >= max_hold
            if hit_target or hit_hold:
                exits[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits