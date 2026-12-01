import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "rank_window": (50, 250, "int"),
    "entry_pct": (0.55, 0.85, "float"),
    "exit_pct": (0.25, 0.55, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df, lookback, rank_window, entry_pct, exit_pct, max_hold):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    ret_n = close / close.shift(lookback) - 1.0

    vol_n = log_ret.rolling(window=lookback, min_periods=lookback).std()

    denom = vol_n * math.sqrt(lookback)
    s = ret_n / denom.replace(0.0, np.nan)

    def pct_rank_last(x):
        if np.isnan(x[-1]):
            return np.nan
        valid = x[~np.isnan(x)]
        if valid.size == 0:
            return np.nan
        last = x[-1]
        return float((valid <= last).sum()) / float(valid.size)

    s_percentile = s.rolling(window=rank_window, min_periods=rank_window).apply(
        pct_rank_last, raw=True
    )

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["vol_n"] = vol_n
    out["s"] = s
    out["s_percentile"] = s_percentile

    return out


def generate_signals(df, lookback, rank_window, entry_pct, exit_pct, max_hold):
    ind = indicators(df, lookback, rank_window, entry_pct, exit_pct, max_hold)

    s = ind["s"]
    s_pct = ind["s_percentile"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    s_vals = s.to_numpy()
    pct_vals = s_pct.to_numpy()

    in_position = False
    bars_in_position = 0

    for i in range(n):
        cur_s = s_vals[i]
        cur_pct = pct_vals[i]

        if not in_position:
            if (
                not np.isnan(cur_pct)
                and not np.isnan(cur_s)
                and cur_pct >= entry_pct
                and cur_s > 0.0
            ):
                entries.iat[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            decay_exit = (not np.isnan(cur_pct)) and (cur_pct < exit_pct)
            negative_exit = (not np.isnan(cur_s)) and (cur_s < 0.0)
            time_exit = bars_in_position >= max_hold

            if decay_exit or negative_exit or time_exit:
                exits.iat[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits