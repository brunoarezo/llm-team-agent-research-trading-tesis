import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 60, "int"),
    "mom_len": (5, 40, "int"),
    "atr_n": (5, 30, "int"),
    "atr_lag": (3, 20, "int"),
}


def indicators(df, ma_len, mom_len, atr_n, atr_lag):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    mom = close.pct_change(mom_len)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_prev = atr.shift(atr_lag)
    atr_slope = atr - atr_prev

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["mom"] = mom
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["atr_slope"] = atr_slope
    return out


def generate_signals(df, ma_len, mom_len, atr_n, atr_lag):
    ind = indicators(df, ma_len, mom_len, atr_n, atr_lag)
    close = df["close"]

    above_ma = close > ind["ma"]
    positive_mom = ind["mom"] > 0
    vol_compressing = ind["atr"] < ind["atr_prev"]

    valid = ind["ma"].notna() & ind["mom"].notna() & ind["atr_slope"].notna()

    entries = above_ma & positive_mom & vol_compressing & valid
    exits = (~above_ma | (ind["mom"] < 0)) & valid

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits