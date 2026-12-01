import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (60, 200, "int"),
    "ma_len": (20, 100, "int"),
    "vol_win": (10, 40, "int"),
    "vol_med_win": (120, 400, "int"),
    "vol_cap": (1.2, 3.0, "float"),
}


def indicators(df, lookback, ma_len, vol_win, vol_med_win, vol_cap):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    cum_ret = log_ret.rolling(lookback).sum()

    ma = close.rolling(ma_len).mean()

    realized_vol = log_ret.rolling(vol_win).std()
    vol_median = realized_vol.rolling(vol_med_win).median()
    vol_ratio = realized_vol / vol_median

    out = pd.DataFrame(index=df.index)
    out["cum_ret"] = cum_ret
    out["ma"] = ma
    out["close_vs_ma"] = close - ma
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio
    out["vol_cap_level"] = vol_cap
    return out


def generate_signals(df, lookback, ma_len, vol_win, vol_med_win, vol_cap):
    ind = indicators(df, lookback, ma_len, vol_win, vol_med_win, vol_cap)
    close = df["close"]

    cum_ret_pos = ind["cum_ret"] > 0
    above_ma = close > ind["ma"]
    vol_ok = ind["vol_ratio"] <= vol_cap

    entries = cum_ret_pos & above_ma & vol_ok

    cum_ret_neg = ind["cum_ret"] < 0
    below_ma = close < ind["ma"]
    vol_bad = ind["vol_ratio"] > vol_cap

    exits = cum_ret_neg | below_ma | vol_bad

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits