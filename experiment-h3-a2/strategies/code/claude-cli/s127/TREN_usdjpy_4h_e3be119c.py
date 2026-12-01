import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_n": (5, 30, "int"),
    "slow_n": (20, 100, "int"),
    "vol_n": (10, 50, "int"),
    "vol_median_n": (200, 800, "int"),
    "exit_n": (10, 60, "int"),
}


def indicators(df, fast_n, slow_n, vol_n, vol_median_n, exit_n):
    close = df["close"]

    fast_ma = close.rolling(fast_n).mean()
    slow_ma = close.rolling(slow_n).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_n).std()
    vol_median = realized_vol.rolling(vol_median_n).median()

    channel_low = close.shift(1).rolling(exit_n).min()

    out = pd.DataFrame(index=df.index)
    out["fast_ma"] = fast_ma
    out["slow_ma"] = slow_ma
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["channel_low"] = channel_low
    out["ma_diff"] = fast_ma - slow_ma
    return out


def generate_signals(df, fast_n, slow_n, vol_n, vol_median_n, exit_n):
    ind = indicators(df, fast_n, slow_n, vol_n, vol_median_n, exit_n)
    close = df["close"]

    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]
    realized_vol = ind["realized_vol"]
    vol_median = ind["vol_median"]
    channel_low = ind["channel_low"]

    above = fast_ma > slow_ma
    prev_above = above.shift(1)

    cross_up = above & (~prev_above.fillna(False))
    cross_down = (~above) & (prev_above.fillna(False))

    low_vol_regime = realized_vol < vol_median

    entries = cross_up & low_vol_regime
    entries = entries.fillna(False)

    channel_stop = close < channel_low

    exits = cross_down | channel_stop
    exits = exits.fillna(False)

    valid = fast_ma.notna() & slow_ma.notna() & realized_vol.notna() & vol_median.notna()
    entries = entries & valid
    exits = exits & valid

    return entries, exits