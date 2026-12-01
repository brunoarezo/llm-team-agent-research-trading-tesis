import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "band_k": (1.0, 3.5, "float"),
    "slope_n": (5, 40, "int"),
    "slope_max": (0.02, 0.6, "float"),
    "hold_max": (5, 80, "int"),
}


def _atr(df, n=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, ma_n, band_k, slope_n, slope_max, hold_max):
    close = df["close"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    std = close.rolling(ma_n, min_periods=ma_n).std()
    lower_band = ma - band_k * std

    atr14 = _atr(df, 14)

    slope = (ma - ma.shift(slope_n)) / slope_n
    slope_norm = slope.abs() / atr14.replace(0, np.nan)

    dist_to_ma = close - ma

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["std"] = std
    out["lower_band"] = lower_band
    out["atr14"] = atr14
    out["slope"] = slope
    out["slope_norm"] = slope_norm
    out["dist_to_ma"] = dist_to_ma
    return out


def generate_signals(df, ma_n, band_k, slope_n, slope_max, hold_max):
    ind = indicators(df, ma_n, band_k, slope_n, slope_max, hold_max)

    close = df["close"]
    ma = ind["ma"]
    lower_band = ind["lower_band"]
    slope_norm = ind["slope_norm"]

    valid = ma.notna() & lower_band.notna() & slope_norm.notna()

    below_band = close < lower_band
    flat_ma = slope_norm < slope_max

    entries_raw = below_band & flat_ma & valid
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    ma_vals = ma.values
    entry_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entry_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            crossed_back = (not np.isnan(ma_vals[i])) and (close_vals[i] >= ma_vals[i])
            timed_out = bars_in_trade >= hold_max
            if crossed_back or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits