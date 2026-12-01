import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (10, 60, "int"),
    "n_sigma": (10, 60, "int"),
    "k_banda": (1.0, 3.5, "float"),
    "hold_max": (3, 40, "int"),
    "stop_sigma": (0.5, 4.0, "float"),
}


def indicators(df, n_ma, n_sigma, k_banda, hold_max, stop_sigma):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(n_ma).mean()
    ret = close.pct_change()
    sigma = ret.rolling(n_sigma).std()

    lower_band = ma - k_banda * sigma * close

    bar_range = (high - low)
    absorption_level = low + bar_range / 2.0

    dist_to_ma = (close - ma) / close

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sigma"] = sigma
    out["lower_band"] = lower_band
    out["absorption_level"] = absorption_level
    out["dist_to_ma"] = dist_to_ma
    return out


def generate_signals(df, n_ma, n_sigma, k_banda, hold_max, stop_sigma):
    close = df["close"]
    ind = indicators(df, n_ma, n_sigma, k_banda, hold_max, stop_sigma)

    ma = ind["ma"]
    sigma = ind["sigma"]
    lower_band = ind["lower_band"]
    absorption_level = ind["absorption_level"]

    valid = ma.notna() & sigma.notna()

    raw_entry = (
        valid
        & (close < lower_band)
        & (close > absorption_level)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    entry_price = np.nan
    entry_sigma = np.nan

    close_vals = close.values
    ma_vals = ma.values
    sigma_vals = sigma.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            c = close_vals[i]
            m = ma_vals[i]
            s = entry_sigma if not np.isnan(entry_sigma) else 0.0

            stop_level = entry_price - stop_sigma * s * entry_price if not np.isnan(entry_price) else -np.inf

            cross_ma = (not np.isnan(m)) and (c >= m)
            time_stop = bars_in_pos >= hold_max
            vol_stop = c < stop_level

            if cross_ma or time_stop or vol_stop:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                entry_price = np.nan
                entry_sigma = np.nan
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
                entry_price = close_vals[i]
                entry_sigma = sigma_vals[i] if not np.isnan(sigma_vals[i]) else 0.0

    return entries, exits