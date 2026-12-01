import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_short": (10, 30, "int"),
    "vol_long": (60, 240, "int"),
    "ratio_thr": (0.6, 0.9, "float"),
    "trend_len": (50, 200, "int"),
    "hold_bars": (12, 60, "int"),
}


def indicators(df, vol_short, vol_long, ratio_thr, trend_len, hold_bars):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    vol_s = log_ret.rolling(vol_short).std()
    vol_l = log_ret.rolling(vol_long).std()

    vol_ratio = vol_s / vol_l
    sma_trend = close.rolling(trend_len).mean()

    out = pd.DataFrame(index=df.index)
    out["vol_short_std"] = vol_s
    out["vol_long_std"] = vol_l
    out["vol_ratio"] = vol_ratio
    out["sma_trend"] = sma_trend
    return out


def generate_signals(df, vol_short, vol_long, ratio_thr, trend_len, hold_bars):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    vol_s = log_ret.rolling(vol_short).std()
    vol_l = log_ret.rolling(vol_long).std()
    vol_ratio = vol_s / vol_l
    sma_trend = close.rolling(trend_len).mean()

    valid = vol_ratio.notna() & sma_trend.notna()

    entries = (vol_ratio < ratio_thr) & (close > sma_trend) & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entries_arr = entries.to_numpy()
    ratio_arr = vol_ratio.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            r = ratio_arr[i]
            expand = (not np.isnan(r)) and (r > 1.0)
            if expand or bars_in_pos >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits