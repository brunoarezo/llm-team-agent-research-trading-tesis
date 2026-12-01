import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (50, 200, "int"),
    "band_len": (10, 40, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, trend_len, band_len, k_sigma, hold_max):
    close = df["close"]

    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()
    sma_band = close.rolling(band_len, min_periods=band_len).mean()
    std_band = close.rolling(band_len, min_periods=band_len).std(ddof=0)
    lower_band = sma_band - k_sigma * std_band

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_band"] = sma_band
    out["std_band"] = std_band
    out["lower_band"] = lower_band
    out["trend_ok"] = close > sma_trend
    out["deep_pullback"] = close <= lower_band
    return out


def generate_signals(df, trend_len, band_len, k_sigma, hold_max):
    close = df["close"]

    ind = indicators(df, trend_len, band_len, k_sigma, hold_max)

    trend_ok_prev = ind["trend_ok"].shift(1)
    deep_pullback_prev = ind["deep_pullback"].shift(1)
    sma_band_prev = ind["sma_band"].shift(1)
    close_prev = close.shift(1)

    raw_entry = (trend_ok_prev & deep_pullback_prev).fillna(False)
    raw_recovery = (close_prev >= sma_band_prev).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_vals = raw_entry.to_numpy()
    recovery_vals = raw_recovery.to_numpy()
    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if recovery_vals[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits