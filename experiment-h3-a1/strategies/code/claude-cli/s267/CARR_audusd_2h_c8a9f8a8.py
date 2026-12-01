import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (80, 250, "int"),
    "band_n": (10, 40, "int"),
    "band_k": (1.0, 3.0, "float"),
    "contraction_n": (2, 6, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, trend_n, band_n, band_k, contraction_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    sma_band = close.rolling(band_n, min_periods=band_n).mean()
    std_band = close.rolling(band_n, min_periods=band_n).std()
    lower_band = sma_band - band_k * std_band

    bar_range = (high - low)
    recent_range = bar_range.rolling(contraction_n, min_periods=contraction_n).mean()
    prior_range = bar_range.shift(contraction_n).rolling(band_n, min_periods=band_n).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_band"] = sma_band
    out["std_band"] = std_band
    out["lower_band"] = lower_band
    out["recent_range"] = recent_range
    out["prior_range"] = prior_range
    out["trend_up"] = close > sma_trend
    out["pullback"] = close < lower_band
    out["contraction"] = recent_range < prior_range
    return out


def generate_signals(df, trend_n, band_n, band_k, contraction_n, hold_max):
    ind = indicators(df, trend_n, band_n, band_k, contraction_n, hold_max)
    close = df["close"]

    entries = (ind["trend_up"] & ind["pullback"] & ind["contraction"]).fillna(False)

    revert_exit = (close > ind["sma_band"]).fillna(False)

    entries_vals = entries.to_numpy()
    revert_vals = revert_exit.to_numpy()
    n = len(df)
    exits_vals = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0
    for i in range(n):
        if in_position:
            bars_in_position += 1
            if revert_vals[i] or bars_in_position >= hold_max:
                exits_vals[i] = True
                in_position = False
                bars_in_position = 0
        if not in_position and entries_vals[i]:
            in_position = True
            bars_in_position = 0

    exits = pd.Series(exits_vals, index=df.index)
    return entries, exits