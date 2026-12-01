import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_bars": (3, 15, "int"),
    "k": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "vol_ratio": (0.4, 1.2, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_bars, k, atr_n, vol_ratio, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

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

    cum_return = close - close.shift(n_bars)
    cum_return_atr = cum_return / atr

    vol_mean_recent = volume.rolling(n_bars, min_periods=n_bars).mean()
    vol_mean_100 = volume.rolling(100, min_periods=100).mean()
    vol_ratio_actual = vol_mean_recent / vol_mean_100

    close_above_low = close - low

    exit_ma = close.rolling(n_bars * 2, min_periods=n_bars * 2).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["cum_return"] = cum_return
    out["cum_return_atr"] = cum_return_atr
    out["vol_mean_recent"] = vol_mean_recent
    out["vol_mean_100"] = vol_mean_100
    out["vol_ratio_actual"] = vol_ratio_actual
    out["close_above_low"] = close_above_low
    out["exit_ma"] = exit_ma
    return out


def generate_signals(df, n_bars, k, atr_n, vol_ratio, hold_max):
    ind = indicators(df, n_bars, k, atr_n, vol_ratio, hold_max)
    close = df["close"]

    cond_drop = ind["cum_return_atr"] < -k
    cond_no_expansion = ind["vol_ratio_actual"] < vol_ratio
    cond_not_freefall = ind["close_above_low"] > 0

    entries_raw = cond_drop & cond_no_expansion & cond_not_freefall
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    exit_ma = ind["exit_ma"]

    for i in range(n):
        if not in_position:
            if entries_raw.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            ma_val = exit_ma.iloc[i]
            close_val = close.iloc[i]
            exit_by_ma = (not math.isnan(ma_val)) and (close_val > ma_val)
            exit_by_time = bars_in_pos >= hold_max
            if exit_by_ma or exit_by_time:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0

    return entries, exits