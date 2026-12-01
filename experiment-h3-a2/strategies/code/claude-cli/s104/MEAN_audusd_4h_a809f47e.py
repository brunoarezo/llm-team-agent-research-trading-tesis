import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "band_k": (1.2, 3.0, "float"),
    "trend_n": (100, 300, "int"),
    "max_hold": (10, 60, "int"),
}


def indicators(df, ma_n, band_k, trend_n, max_hold):
    close = df["close"]

    sma = close.rolling(ma_n).mean()
    std = close.rolling(ma_n).std()
    lower_band = sma - band_k * std

    trend_sma = close.rolling(trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["trend_sma"] = trend_sma
    out["dist_to_lower"] = close - lower_band
    out["dist_to_trend"] = close - trend_sma
    return out


def generate_signals(df, ma_n, band_k, trend_n, max_hold):
    close = df["close"]
    ind = indicators(df, ma_n, band_k, trend_n, max_hold)

    sma = ind["sma"]
    lower_band = ind["lower_band"]
    trend_sma = ind["trend_sma"]

    valid = sma.notna() & lower_band.notna() & trend_sma.notna()

    long_condition = (close < lower_band) & (close > trend_sma) & valid

    entries = long_condition & (~long_condition.shift(1, fill_value=False))

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = sma.to_numpy()
    trend_sma_arr = trend_sma.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_position += 1
            back_to_mean = close_arr[i] > sma_arr[i]
            trend_broken = close_arr[i] < trend_sma_arr[i]
            timed_out = bars_in_position >= max_hold

            if back_to_mean or trend_broken or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits