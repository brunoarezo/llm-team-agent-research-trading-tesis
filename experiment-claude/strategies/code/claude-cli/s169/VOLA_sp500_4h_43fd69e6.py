import pandas as pd
import numpy as np

PARAM_SPACE = {
    "V": (10, 40, "int"),
    "M": (50, 200, "int"),
    "pct": (10, 40, "int"),
    "lookback": (100, 400, "int"),
    "hold_max": (10, 60, "int"),
}


def _realized_vol(df, V):
    log_ret = np.log(df["close"] / df["close"].shift(1))
    return log_ret.rolling(V).std()


def indicators(df, V, M, pct, lookback, hold_max):
    rv = _realized_vol(df, V)
    sma = df["close"].rolling(M).mean()

    rv_pct_rank = rv.rolling(lookback).apply(
        lambda x: (x[:-1] < x[-1]).sum() / (len(x) - 1) * 100
        if len(x) > 1 else np.nan,
        raw=True,
    )
    rv_median = rv.rolling(lookback).median()

    above_sma = df["close"] > sma

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = rv
    out["sma"] = sma
    out["rv_percentile_rank"] = rv_pct_rank
    out["rv_median"] = rv_median
    out["above_sma"] = above_sma
    out["low_vol_threshold_hit"] = rv_pct_rank <= pct
    return out


def generate_signals(df, V, M, pct, lookback, hold_max):
    ind = indicators(df, V, M, pct, lookback, hold_max)

    entries = ind["low_vol_threshold_hit"] & ind["above_sma"]
    entries = entries.fillna(False)

    rv = ind["realized_vol"]
    rv_median = ind["rv_median"]
    above_sma = ind["above_sma"].fillna(False)

    vol_exit_raw = (rv > rv_median).fillna(False)
    trend_exit_raw = ~above_sma

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entries_arr = entries.to_numpy()
    vol_exit_arr = vol_exit_raw.to_numpy()
    trend_exit_arr = trend_exit_raw.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if vol_exit_arr[i] or trend_exit_arr[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits