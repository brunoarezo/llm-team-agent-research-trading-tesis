import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (50, 300, "int"),
    "vol_n": (5, 30, "int"),
    "vol_lookback": (50, 300, "int"),
    "vol_pct": (0.10, 0.45, "float"),
    "hold_max": (50, 500, "int"),
}


def indicators(df, ma_larga, vol_n, vol_lookback, vol_pct, hold_max):
    close = df["close"]

    ma = close.rolling(ma_larga, min_periods=ma_larga).mean()

    log_ret = np.log(close / close.shift(1))
    vr = log_ret.rolling(vol_n, min_periods=vol_n).std()

    vr_low_thr = vr.rolling(vol_lookback, min_periods=vol_lookback).quantile(vol_pct)
    vr_high_thr = vr.rolling(vol_lookback, min_periods=vol_lookback).quantile(1.0 - vol_pct)

    above_ma = (close > ma).astype(int)
    persist_above = above_ma.rolling(3, min_periods=3).sum()

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma
    out["vr"] = vr
    out["vr_low_thr"] = vr_low_thr
    out["vr_high_thr"] = vr_high_thr
    out["persist_above"] = persist_above
    return out


def generate_signals(df, ma_larga, vol_n, vol_lookback, vol_pct, hold_max):
    close = df["close"]
    ind = indicators(df, ma_larga, vol_n, vol_lookback, vol_pct, hold_max)

    ma = ind["ma_larga"]
    vr = ind["vr"]
    vr_low_thr = ind["vr_low_thr"]
    vr_high_thr = ind["vr_high_thr"]
    persist_above = ind["persist_above"]

    valid = ma.notna() & vr.notna() & vr_low_thr.notna() & vr_high_thr.notna()

    entry_cond = (
        (close > ma)
        & (vr < vr_low_thr)
        & (persist_above >= 3)
        & valid
    )

    exit_cond_price = close < ma
    exit_cond_vol = (vr > vr_high_thr) & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entry_arr = entry_cond.to_numpy()
    exit_price_arr = exit_cond_price.to_numpy()
    exit_vol_arr = exit_cond_vol.to_numpy()
    valid_arr = valid.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if valid_arr[i] and entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if exit_price_arr[i] or exit_vol_arr[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits