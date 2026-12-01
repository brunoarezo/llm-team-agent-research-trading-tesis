import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 80, "int"),
    "vol_n": (4, 30, "int"),
    "vol_ref": (30, 200, "int"),
    "vol_k": (0.6, 1.3, "float"),
    "vol_k_out": (1.0, 2.5, "float"),
}


def _realized_vol(close, vol_n):
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(vol_n, min_periods=vol_n).std()


def indicators(df, ma_n, vol_n, vol_ref, vol_k, vol_k_out):
    close = df["close"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    rv = _realized_vol(close, vol_n)
    rv_median = rv.rolling(vol_ref, min_periods=vol_ref).median()

    entry_threshold = rv_median * vol_k
    exit_threshold = rv_median * vol_k_out

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["realized_vol"] = rv
    out["vol_median_ref"] = rv_median
    out["entry_vol_threshold"] = entry_threshold
    out["exit_vol_threshold"] = exit_threshold
    out["close_above_ma"] = close > ma
    out["vol_below_entry_th"] = rv < entry_threshold
    out["vol_above_exit_th"] = rv > exit_threshold
    return out


def generate_signals(df, ma_n, vol_n, vol_ref, vol_k, vol_k_out):
    ind = indicators(df, ma_n, vol_n, vol_ref, vol_k, vol_k_out)

    valid = ind["ma"].notna() & ind["realized_vol"].notna() & ind["vol_median_ref"].notna()

    entries = valid & ind["vol_below_entry_th"] & ind["close_above_ma"]
    exits = valid & (ind["vol_above_exit_th"] | (~ind["close_above_ma"]))

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits