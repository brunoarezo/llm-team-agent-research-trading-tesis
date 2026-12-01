import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vwap_len": (10, 120, "int"),
    "entry_k": (0.1, 2.0, "float"),
    "exit_k": (-1.0, 0.5, "float"),
    "vol_len": (15, 150, "int"),
}


def indicators(df, vwap_len, entry_k, exit_k, vol_len):
    close = df["close"]
    volume = df["volume"]

    pv = close * volume
    sum_pv = pv.rolling(vwap_len, min_periods=vwap_len).sum()
    sum_v = volume.rolling(vwap_len, min_periods=vwap_len).sum()
    vwap = sum_pv / sum_v.replace(0.0, np.nan)

    log_ret = np.log(close / close.shift(1))
    sigma = log_ret.rolling(vol_len, min_periods=vol_len).std()

    denom = vwap * sigma * math.sqrt(vwap_len)
    denom = denom.replace(0.0, np.nan)

    dist = (close - vwap) / denom

    out = pd.DataFrame(index=df.index)
    out["vwap"] = vwap
    out["sigma"] = sigma
    out["dist"] = dist
    return out


def generate_signals(df, vwap_len, entry_k, exit_k, vol_len):
    ind = indicators(df, vwap_len, entry_k, exit_k, vol_len)
    dist = ind["dist"]

    entries = dist > entry_k
    exits = dist < exit_k

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits