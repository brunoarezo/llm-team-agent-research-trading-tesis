import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_len": (5, 30, "int"),
    "rank_len": (100, 500, "int"),
    "q_vol": (0.3, 0.7, "float"),
    "hysteresis": (0.02, 0.2, "float"),
    "ma_len": (10, 100, "int"),
}


def indicators(df, vol_len, rank_len, q_vol, hysteresis, ma_len):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_len).std()

    vol_threshold = realized_vol.rolling(rank_len, min_periods=rank_len).quantile(q_vol)
    vol_threshold_exit = vol_threshold * (1.0 + hysteresis)

    ma = close.rolling(ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_threshold"] = vol_threshold
    out["vol_threshold_exit"] = vol_threshold_exit
    out["ma"] = ma
    out["close"] = close
    return out


def generate_signals(df, vol_len, rank_len, q_vol, hysteresis, ma_len):
    ind = indicators(df, vol_len, rank_len, q_vol, hysteresis, ma_len)

    realized_vol = ind["realized_vol"]
    vol_threshold = ind["vol_threshold"]
    vol_threshold_exit = ind["vol_threshold_exit"]
    ma = ind["ma"]
    close = ind["close"]

    valid = realized_vol.notna() & vol_threshold.notna() & ma.notna()

    entries = valid & (realized_vol < vol_threshold) & (close > ma)
    exits = valid & ((realized_vol > vol_threshold_exit) | (close < ma))

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits