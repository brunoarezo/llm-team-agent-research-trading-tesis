import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (3, 15, "int"),
    "n": (30, 120, "int"),
    "z_ret": (1.0, 3.0, "float"),
    "vol_ratio": (0.5, 1.2, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, k, n, z_ret, vol_ratio, hold_max):
    close = df["close"]
    volume = df["volume"]

    ret_k = close / close.shift(k) - 1.0
    ret_k_std = ret_k.rolling(n).std()

    vol_sum_k = volume.rolling(k).sum()
    vol_sum_k_mean = vol_sum_k.rolling(n).mean()

    sma_k = close.rolling(k).mean()
    sma_200 = close.rolling(200).mean()

    threshold_ret = -z_ret * ret_k_std
    threshold_vol = vol_ratio * vol_sum_k_mean

    out = pd.DataFrame(index=df.index)
    out["ret_k"] = ret_k
    out["ret_k_std"] = ret_k_std
    out["threshold_ret"] = threshold_ret
    out["vol_sum_k"] = vol_sum_k
    out["vol_sum_k_mean"] = vol_sum_k_mean
    out["threshold_vol"] = threshold_vol
    out["sma_k"] = sma_k
    out["sma_200"] = sma_200
    out["close"] = close
    return out


def generate_signals(df, k, n, z_ret, vol_ratio, hold_max):
    ind = indicators(df, k, n, z_ret, vol_ratio, hold_max)
    close = df["close"]

    entry_cond = (
        (ind["ret_k"] < ind["threshold_ret"])
        & (ind["vol_sum_k"] < ind["threshold_vol"])
        & (close > ind["sma_200"])
        & ind["ret_k_std"].notna()
        & ind["vol_sum_k_mean"].notna()
        & ind["sma_200"].notna()
    )

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    entry_cond_arr = entry_cond.to_numpy()
    sma_k_arr = ind["sma_k"].to_numpy()
    close_arr = close.to_numpy()

    for i in range(n_bars):
        if not in_position:
            if entry_cond_arr[i]:
                entries.iat[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            recovered = (not np.isnan(sma_k_arr[i])) and (close_arr[i] > sma_k_arr[i])
            timed_out = bars_held >= hold_max
            if recovered or timed_out:
                exits.iat[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits