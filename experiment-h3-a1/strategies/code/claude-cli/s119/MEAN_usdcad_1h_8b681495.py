import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "band_k": (1.0, 3.0, "float"),
    "stop_k": (2.5, 5.0, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df, ma_n, band_k, stop_k, max_hold):
    close = df["close"]
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    std = close.rolling(window=ma_n, min_periods=ma_n).std(ddof=0)
    lower_band = ma - band_k * std
    stop_band = ma - stop_k * std

    return pd.DataFrame(
        {
            "ma": ma,
            "std": std,
            "lower_band": lower_band,
            "stop_band": stop_band,
        },
        index=df.index,
    )


def generate_signals(df, ma_n, band_k, stop_k, max_hold):
    ind = indicators(df, ma_n, band_k, stop_k, max_hold)

    close = df["close"]
    low = df["low"]
    ma = ind["ma"]
    lower_band = ind["lower_band"]
    stop_band = ind["stop_band"]

    raw_entry = (close < lower_band) & (close > low)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    ma_vals = ma.values
    stop_vals = stop_band.values
    raw_entry_vals = raw_entry.values

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iat[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            c = close_vals[i]
            m = ma_vals[i]
            s = stop_vals[i]
            exit_cond = False
            if not np.isnan(m) and c > m:
                exit_cond = True
            if bars_in_pos >= max_hold:
                exit_cond = True
            if not np.isnan(s) and c < s:
                exit_cond = True

            if exit_cond:
                exits.iat[i] = True
                in_position = False
                bars_in_pos = 0

    return entries, exits