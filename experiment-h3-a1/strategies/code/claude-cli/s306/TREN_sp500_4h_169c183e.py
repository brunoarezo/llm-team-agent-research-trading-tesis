import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "fast_n": (5, 30, "int"),
    "slow_n": (20, 80, "int"),
    "vol_n": (5, 30, "int"),
    "vol_mult": (0.6, 1.4, "float"),
    "max_hold": (20, 120, "int"),
}


def indicators(df, fast_n, slow_n, vol_n, vol_mult, max_hold):
    close = df["close"]

    fast_ma = close.rolling(fast_n).mean()
    slow_ma = close.rolling(slow_n).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_n).std()
    vol_median = realized_vol.rolling(250, min_periods=vol_n).median()
    vol_threshold = vol_median * vol_mult

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["vol_threshold"] = vol_threshold
    return out


def generate_signals(df, fast_n, slow_n, vol_n, vol_mult, max_hold):
    close = df["close"]

    ind = indicators(df, fast_n, slow_n, vol_n, vol_mult, max_hold)
    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]
    realized_vol = ind["realized_vol"]
    vol_threshold = ind["vol_threshold"]

    trend_up = (close > fast_ma) & (fast_ma > slow_ma)
    low_vol = realized_vol < vol_threshold

    raw_entry = trend_up & low_vol
    raw_entry = raw_entry.fillna(False)

    trend_exit = (close < fast_ma).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    valid = ~(fast_ma.isna() | slow_ma.isna() | realized_vol.isna() | vol_threshold.isna())

    for i in range(n):
        if not in_position:
            if valid.iloc[i] and raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            exit_signal = trend_exit.iloc[i] or bars_in_trade >= max_hold
            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits