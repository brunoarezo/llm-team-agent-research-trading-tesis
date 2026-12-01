import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (60, 300, "int"),
    "persist_n": (2, 20, "int"),
    "vol_n": (10, 60, "int"),
    "vol_lookback": (100, 500, "int"),
    "vol_mult": (1.2, 3.0, "float"),
}


def indicators(df, ma_larga, persist_n, vol_n, vol_lookback, vol_mult):
    close = df["close"]

    ma = close.rolling(ma_larga, min_periods=ma_larga).mean()

    log_ret = np.log(close / close.shift(1))
    vr = log_ret.rolling(vol_n, min_periods=vol_n).std()

    vr_median = vr.rolling(vol_lookback, min_periods=vol_lookback).median()

    above_ma = (close > ma).astype(float)
    persist_count = above_ma.rolling(persist_n, min_periods=persist_n).sum()
    persist_ok = (persist_count == persist_n)

    vol_regime_ok = vr < vr_median
    vol_stress = vr > (vr_median * vol_mult)

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma
    out["vr"] = vr
    out["vr_median"] = vr_median
    out["persist_count"] = persist_count
    out["persist_ok"] = persist_ok.astype(float)
    out["vol_regime_ok"] = vol_regime_ok.astype(float)
    out["vol_stress"] = vol_stress.astype(float)
    out["below_ma"] = (close < ma).astype(float)

    return out


def generate_signals(df, ma_larga, persist_n, vol_n, vol_lookback, vol_mult):
    ind = indicators(df, ma_larga, persist_n, vol_n, vol_lookback, vol_mult)

    valid = ind["ma_larga"].notna() & ind["vr"].notna() & ind["vr_median"].notna()

    entries = (
        (ind["persist_ok"] == 1.0)
        & (ind["vol_regime_ok"] == 1.0)
        & valid
    )

    exits = (
        (ind["below_ma"] == 1.0)
        | (ind["vol_stress"] == 1.0)
    ) & valid

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits