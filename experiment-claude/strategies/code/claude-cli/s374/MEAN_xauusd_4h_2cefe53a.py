import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_window": (10, 40, "int"),
    "band_k": (1.0, 3.5, "float"),
    "vol_quiet": (0.5, 1.2, "float"),
    "trend_window": (50, 150, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, ma_window, band_k, vol_quiet, trend_window, hold_max):
    close = df["close"]
    volume = df["volume"]

    ma = close.rolling(ma_window, min_periods=ma_window).mean()
    std = close.rolling(ma_window, min_periods=ma_window).std()
    lower_band = ma - band_k * std

    vol_ma = volume.rolling(ma_window, min_periods=ma_window).mean()

    trend_ma = close.rolling(trend_window, min_periods=trend_window).mean()
    trend_floor = trend_ma * (1 - 0.06)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["std"] = std
    out["lower_band"] = lower_band
    out["vol_ma"] = vol_ma
    out["vol_ratio"] = volume / vol_ma
    out["trend_ma"] = trend_ma
    out["trend_floor"] = trend_floor
    return out


def generate_signals(df, ma_window, band_k, vol_quiet, trend_window, hold_max):
    close = df["close"]
    ind = indicators(df, ma_window, band_k, vol_quiet, trend_window, hold_max)

    below_band = close < ind["lower_band"]
    quiet_activity = df["volume"] < (vol_quiet * ind["vol_ma"])
    not_structural_break = close > ind["trend_floor"]

    valid = ind["ma"].notna() & ind["std"].notna() & ind["vol_ma"].notna() & ind["trend_ma"].notna()

    entries = below_band & quiet_activity & not_structural_break & valid
    entries = entries.fillna(False)

    reverted = close > ind["ma"]
    reverted = reverted.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if reverted.iloc[i] or bars_in_pos >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
            elif entries.iloc[i]:
                entries.iloc[i] = False
        else:
            if entries.iloc[i]:
                in_position = True
                bars_in_pos = 0

    return entries, exits