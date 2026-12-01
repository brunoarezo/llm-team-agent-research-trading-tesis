import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "lookback": (30, 150, "int"),
    "pct": (10.0, 40.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, vol_n, lookback, pct, hold_max):
    log_ret = np.log(df["close"] / df["close"].shift(1))
    rv = log_ret.rolling(vol_n).std()

    rv_pct_rank = rv.rolling(lookback).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )
    rv_median = rv.rolling(lookback).median()

    prev_bullish = (df["close"] > df["open"]).shift(1)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rv"] = rv
    out["rv_pct_rank"] = rv_pct_rank
    out["rv_median"] = rv_median
    out["prev_bullish"] = prev_bullish.astype(float)

    return out


def generate_signals(df, vol_n, lookback, pct, hold_max):
    ind = indicators(df, vol_n, lookback, pct, hold_max)

    rv = ind["rv"]
    rv_pct_rank = ind["rv_pct_rank"]
    rv_median = ind["rv_median"]
    prev_bullish = ind["prev_bullish"].fillna(0).astype(bool)

    compressed = rv_pct_rank <= pct
    entry_cond = compressed & prev_bullish & rv.notna() & rv_median.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entry_arr = entry_cond.values
    rv_arr = rv.values
    rv_med_arr = rv_median.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            expansion = (
                not np.isnan(rv_arr[i])
                and not np.isnan(rv_med_arr[i])
                and rv_arr[i] > rv_med_arr[i]
            )
            timed_out = bars_in_pos >= hold_max
            if expansion or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits