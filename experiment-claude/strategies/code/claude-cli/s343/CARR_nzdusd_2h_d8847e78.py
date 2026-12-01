import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_lookback": (5, 30, "int"),
    "rank_lookback": (30, 150, "int"),
    "vol_pct": (0.2, 0.6, "float"),
    "ma_len": (10, 80, "int"),
}


def indicators(df, vol_lookback, rank_lookback, vol_pct, ma_len):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(vol_lookback).std()

    vol_rank = vol.rolling(rank_lookback).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    ma = close.rolling(ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["vol"] = vol
    out["vol_rank"] = vol_rank
    out["vol_pct_threshold"] = vol_pct
    out["ma"] = ma
    out["close"] = close
    return out


def generate_signals(df, vol_lookback, rank_lookback, vol_pct, ma_len):
    ind = indicators(df, vol_lookback, rank_lookback, vol_pct, ma_len)

    vol_compressed = ind["vol_rank"] < vol_pct
    above_ma = ind["close"] > ind["ma"]
    below_ma = ind["close"] < ind["ma"]
    vol_expanded = ind["vol_rank"] >= vol_pct

    entries_raw = vol_compressed & above_ma
    exits_raw = vol_expanded | below_ma

    entries = entries_raw.shift(1).fillna(False).astype(bool)
    exits = exits_raw.shift(1).fillna(False).astype(bool)

    return entries, exits