import pandas as pd
import numpy as np

PARAM_SPACE = {
    "len_media": (20, 80, "int"),
    "n_desv": (1.0, 3.5, "float"),
    "factor_actividad": (1.0, 2.0, "float"),
    "hold_max": (4, 24, "int"),
}


def indicators(df, len_media, n_desv, factor_actividad, hold_max):
    close = df["close"]
    volume = df["volume"]

    sma = close.rolling(window=len_media, min_periods=len_media).mean()

    returns = close.pct_change()
    ret_std = returns.rolling(window=len_media, min_periods=len_media).std()
    price_std = ret_std * close

    lower_band = sma - n_desv * price_std

    vol_media = volume.rolling(window=len_media, min_periods=len_media).mean()
    vol_ratio = volume / vol_media

    displacement = (close - sma) / price_std.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["price_std"] = price_std
    out["lower_band"] = lower_band
    out["vol_media"] = vol_media
    out["vol_ratio"] = vol_ratio
    out["displacement"] = displacement

    return out


def generate_signals(df, len_media, n_desv, factor_actividad, hold_max):
    close = df["close"]
    ind = indicators(df, len_media, n_desv, factor_actividad, hold_max)

    sma = ind["sma"]
    lower_band = ind["lower_band"]
    vol_ratio = ind["vol_ratio"]

    raw_entry = (close < lower_band) & (vol_ratio > factor_actividad)
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    close_vals = close.values
    sma_vals = sma.values
    raw_entry_vals = raw_entry.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            revert = (not np.isnan(sma_vals[i])) and (close_vals[i] >= sma_vals[i])
            timed_out = bars_in_position >= hold_max
            if revert or timed_out:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits