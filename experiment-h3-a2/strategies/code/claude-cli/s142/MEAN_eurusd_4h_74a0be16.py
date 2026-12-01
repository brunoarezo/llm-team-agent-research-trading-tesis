import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_ma": (20, 100, "int"),
    "slope_lb": (5, 40, "int"),
    "band_ma": (10, 40, "int"),
    "band_k": (1.0, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, trend_ma, slope_lb, band_ma, band_k, hold_max):
    close = df["close"]

    trend_ma_series = close.rolling(trend_ma).mean()
    trend_ma_prev = trend_ma_series.shift(slope_lb)
    trend_slope_up = trend_ma_series - trend_ma_prev

    returns = close.pct_change()
    band_mean = close.rolling(band_ma).mean()
    band_std = returns.rolling(band_ma).std()
    lower_band = band_mean * (1.0 - band_k * band_std)

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["trend_ma"] = trend_ma_series
    out["trend_ma_prev"] = trend_ma_prev
    out["trend_slope_up"] = trend_slope_up
    out["band_mean"] = band_mean
    out["band_std"] = band_std
    out["lower_band"] = lower_band
    return out


def generate_signals(df, trend_ma, slope_lb, band_ma, band_k, hold_max):
    ind = indicators(df, trend_ma, slope_lb, band_ma, band_k, hold_max)
    close = df["close"]

    above_trend = close > ind["trend_ma"]
    slope_positive = ind["trend_ma"] > ind["trend_ma_prev"]
    below_lower_band = close < ind["lower_band"]

    raw_entry = (above_trend & slope_positive & below_lower_band).fillna(False)
    mean_reached = (close > ind["band_mean"]).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if bool(mean_reached.iloc[i]) or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if bool(raw_entry.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits