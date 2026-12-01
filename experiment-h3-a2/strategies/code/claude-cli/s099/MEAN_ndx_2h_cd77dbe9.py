import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 50, "int"),
    "band_mult": (1.0, 3.0, "float"),
    "trend_ma": (50, 300, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_n, band_mult, trend_ma, hold_max):
    close = df["close"]

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    std = close.rolling(window=ma_n, min_periods=ma_n).std()
    lower_band = ma - band_mult * std
    trend_ma_series = close.rolling(window=trend_ma, min_periods=trend_ma).mean()

    dist_to_lower = close - lower_band

    out = pd.DataFrame(
        {
            "ma": ma,
            "std": std,
            "lower_band": lower_band,
            "trend_ma": trend_ma_series,
            "dist_to_lower": dist_to_lower,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, band_mult, trend_ma, hold_max):
    ind = indicators(df, ma_n, band_mult, trend_ma, hold_max)
    close = df["close"]
    ma = ind["ma"]
    lower_band = ind["lower_band"]
    trend_ma_series = ind["trend_ma"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    close_vals = close.values
    ma_vals = ma.values
    lower_vals = lower_band.values
    trend_vals = trend_ma_series.values

    for i in range(n):
        if not in_position:
            if (
                not np.isnan(lower_vals[i])
                and not np.isnan(trend_vals[i])
                and close_vals[i] < lower_vals[i]
                and close_vals[i] > trend_vals[i]
            ):
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            crossed_back = (not np.isnan(ma_vals[i])) and (close_vals[i] > ma_vals[i])
            time_stop = bars_held >= hold_max
            if crossed_back or time_stop:
                exits.iloc[i] = True
                in_position = False

    return entries, exits