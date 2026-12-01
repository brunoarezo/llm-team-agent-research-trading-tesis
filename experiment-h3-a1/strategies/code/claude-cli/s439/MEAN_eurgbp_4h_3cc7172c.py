import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (20, 300, "int"),
    "band_k": (1.0, 3.5, "float"),
    "max_hold": (10, 60, "int"),
    "stop_k": (2.5, 6.0, "float"),
}


def indicators(df, ma_len, band_k, max_hold, stop_k):
    close = df["close"]

    ma = close.rolling(ma_len).mean().shift(1)
    sigma_price = close.rolling(ma_len).std().shift(1)

    log_ret = np.log(close / close.shift(1))
    sigma_ret = log_ret.rolling(ma_len).std().shift(1)

    lower_band = ma - band_k * sigma_price
    stop_band = ma - stop_k * sigma_price

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sigma_price"] = sigma_price
    out["sigma_ret"] = sigma_ret
    out["lower_band"] = lower_band
    out["stop_band"] = stop_band
    return out


def generate_signals(df, ma_len, band_k, max_hold, stop_k):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, ma_len, band_k, max_hold, stop_k)
    ma = ind["ma"]
    lower_band = ind["lower_band"]
    stop_band = ind["stop_band"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    below_band = close < lower_band
    not_at_low = close > low
    entry_cond = (below_band & not_at_low).fillna(False).to_numpy()

    close_vals = close.to_numpy()
    ma_vals = ma.to_numpy()
    stop_vals = stop_band.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            cross_above_ma = (not np.isnan(ma_vals[i])) and close_vals[i] > ma_vals[i]
            stop_hit = (not np.isnan(stop_vals[i])) and close_vals[i] < stop_vals[i]
            time_hit = bars_in_position >= max_hold

            if cross_above_ma or stop_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entry_cond[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits