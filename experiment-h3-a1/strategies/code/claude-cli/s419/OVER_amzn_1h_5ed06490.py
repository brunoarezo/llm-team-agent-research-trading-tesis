import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_lookback": (10, 30, "int"),
    "pct_vol": (50, 80, "int"),
    "ret_max": (0.02, 0.05, "float"),
}


def indicators(df, vol_lookback, pct_vol, ret_max):
    close = df["close"]

    daily_ret = close.pct_change()

    realized_vol = daily_ret.rolling(window=vol_lookback, min_periods=vol_lookback).std()

    vol_rank = realized_vol.rolling(window=250, min_periods=vol_lookback).rank(pct=True) * 100.0

    session_ret_abs = daily_ret.abs()

    out = pd.DataFrame(index=df.index)
    out["daily_ret"] = daily_ret
    out["realized_vol"] = realized_vol
    out["vol_rank"] = vol_rank
    out["session_ret_abs"] = session_ret_abs
    return out


def generate_signals(df, vol_lookback, pct_vol, ret_max):
    ind = indicators(df, vol_lookback, pct_vol, ret_max)

    vol_rank = ind["vol_rank"]
    session_ret_abs = ind["session_ret_abs"]

    valid = vol_rank.notna() & session_ret_abs.notna()

    entries = valid & (vol_rank <= pct_vol) & (session_ret_abs <= ret_max)

    exits = entries.shift(1, fill_value=False)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits