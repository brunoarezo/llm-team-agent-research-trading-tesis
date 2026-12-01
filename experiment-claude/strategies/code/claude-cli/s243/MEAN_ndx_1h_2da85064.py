import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "k": (1.0, 3.5, "float"),
    "vol_n": (10, 40, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_n, k, vol_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    ma = close.rolling(ma_n).mean()
    sigma = close.rolling(ma_n).std()
    lower_band = ma - k * sigma

    vol_median = volume.rolling(vol_n).median()

    hour = df.index.hour
    is_last_hour = pd.Series(hour, index=df.index) == 21

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sigma"] = sigma
    out["lower_band"] = lower_band
    out["vol_median"] = vol_median
    out["is_last_hour"] = is_last_hour
    out["dist_to_band"] = close - lower_band
    return out


def generate_signals(df, ma_n, k, vol_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, ma_n, k, vol_n, hold_max)
    ma = ind["ma"]
    lower_band = ind["lower_band"]
    vol_median = ind["vol_median"]
    is_last_hour = ind["is_last_hour"]

    raw_entry = (
        (close < lower_band)
        & (~is_last_hour)
        & (volume > vol_median)
        & ma.notna()
        & vol_median.notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    ma_vals = ma.values
    raw_entry_vals = raw_entry.values
    n = len(df)

    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            reverted = close_vals[i] >= ma_vals[i] if not np.isnan(ma_vals[i]) else False
            timed_out = bars_in_trade >= hold_max
            if reverted or timed_out:
                exits_vals[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry_vals[i]:
                entries_vals[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries_vals, index=df.index)
    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits