import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "er_n": (5, 30, "int"),
    "er_min": (0.2, 0.6, "float"),
    "vol_n": (5, 30, "int"),
}


def indicators(df, ma_n, er_n, er_min, vol_n):
    close = df["close"]

    ma = close.rolling(ma_n).mean()

    net_change = (close - close.shift(er_n)).abs()
    total_change = close.diff().abs().rolling(er_n).sum()
    er = net_change / total_change.replace(0, np.nan)

    ret = close.pct_change()
    realized_vol = ret.rolling(vol_n).std()
    vol_median = realized_vol.rolling(vol_n * 4).median()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["er"] = er
    out["er_min"] = er_min
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    return out


def generate_signals(df, ma_n, er_n, er_min, vol_n):
    ind = indicators(df, ma_n, er_n, er_min, vol_n)
    close = df["close"]

    above_ma = close > ind["ma"]
    er_ok = ind["er"] > er_min
    vol_ok = ind["realized_vol"] < ind["vol_median"]

    entries = above_ma & er_ok & vol_ok

    below_ma = close < ind["ma"]
    er_lost = ind["er"] < (er_min / 2.0)
    exits = below_ma | er_lost

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits