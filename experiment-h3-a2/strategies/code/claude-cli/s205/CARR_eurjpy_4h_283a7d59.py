import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "pct_vol": (10.0, 40.0, "float"),
    "ma_n": (10, 80, "int"),
    "lookback": (40, 250, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df, vol_n, pct_vol, ma_n, lookback, hold_max):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(window=vol_n).std()

    low_thresh = realized_vol.rolling(window=lookback).quantile(pct_vol / 100.0)
    high_thresh = realized_vol.rolling(window=lookback).quantile(1.0 - pct_vol / 100.0)

    ma = close.rolling(window=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_low_thresh"] = low_thresh
    out["vol_high_thresh"] = high_thresh
    out["ma"] = ma
    out["close_above_ma"] = close > ma
    return out


def generate_signals(df, vol_n, pct_vol, ma_n, lookback, hold_max):
    ind = indicators(df, vol_n, pct_vol, ma_n, lookback, hold_max)

    close = df["close"]
    realized_vol = ind["realized_vol"]
    low_thresh = ind["vol_low_thresh"]
    high_thresh = ind["vol_high_thresh"]
    above_ma = ind["close_above_ma"]

    vol_is_low = realized_vol < low_thresh
    vol_is_high = realized_vol > high_thresh
    below_ma = ~above_ma

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    valid = (
        realized_vol.notna()
        & low_thresh.notna()
        & high_thresh.notna()
        & ind["ma"].notna()
    )

    for i in range(n):
        if not valid.iloc[i]:
            continue

        if not in_position:
            if bool(vol_is_low.iloc[i]) and bool(above_ma.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            exit_signal = bool(vol_is_high.iloc[i]) or bool(below_ma.iloc[i]) or (bars_in_position >= hold_max)
            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits