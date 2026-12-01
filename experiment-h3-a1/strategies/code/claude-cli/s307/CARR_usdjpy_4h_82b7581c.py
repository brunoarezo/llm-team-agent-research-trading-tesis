import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (80, 300, "int"),
    "n_persist": (2, 20, "int"),
    "vol_n": (5, 40, "int"),
    "vol_median_n": (100, 400, "int"),
    "vol_stop": (1.1, 2.5, "float"),
}


def indicators(df, ma_larga, n_persist, vol_n, vol_median_n, vol_stop):
    close = df["close"]

    sma_larga = close.rolling(ma_larga, min_periods=ma_larga).mean()

    log_ret = np.log(close / close.shift(1))
    real_vol = log_ret.rolling(vol_n, min_periods=vol_n).std()

    vol_median = real_vol.rolling(vol_median_n, min_periods=vol_median_n).median()

    above_ma = close > sma_larga
    persist_count = above_ma.astype(int).groupby((~above_ma).cumsum()).cumsum()

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["real_vol"] = real_vol
    out["vol_median"] = vol_median
    out["persist_count"] = persist_count
    out["above_ma"] = above_ma
    out["vol_contracted"] = real_vol < vol_median
    out["vol_stressed"] = real_vol > (vol_stop * vol_median)

    return out


def generate_signals(df, ma_larga, n_persist, vol_n, vol_median_n, vol_stop):
    ind = indicators(df, ma_larga, n_persist, vol_n, vol_median_n, vol_stop)

    valid = ind["sma_larga"].notna() & ind["real_vol"].notna() & ind["vol_median"].notna()

    entries = (
        (ind["persist_count"] >= n_persist)
        & ind["vol_contracted"]
        & valid
    )

    exits = (
        (~ind["above_ma"])
        | ind["vol_stressed"]
    ) & valid

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits