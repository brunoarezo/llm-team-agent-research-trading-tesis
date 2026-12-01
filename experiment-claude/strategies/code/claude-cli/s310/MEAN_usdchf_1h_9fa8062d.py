import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_n": (3, 15, "int"),
    "vol_n": (20, 100, "int"),
    "k_entry": (1.0, 4.0, "float"),
    "ma_n": (10, 60, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ret_n, vol_n, k_entry, ma_n, hold_max):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    cum_ret = log_ret.rolling(ret_n).sum()
    vol = log_ret.rolling(vol_n).std()

    ma = close.rolling(ma_n).mean()
    ma_std = close.rolling(ma_n).std()
    dist_to_ma = (close - ma) / ma_std.replace(0, np.nan)

    z_score = cum_ret / (vol * np.sqrt(ret_n)).replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["cum_ret"] = cum_ret
    out["vol"] = vol
    out["z_score"] = z_score
    out["ma"] = ma
    out["ma_std"] = ma_std
    out["dist_to_ma"] = dist_to_ma
    return out


def generate_signals(df, ret_n, vol_n, k_entry, ma_n, hold_max):
    close = df["close"]
    ind = indicators(df, ret_n, vol_n, k_entry, ma_n, hold_max)

    cum_ret = ind["cum_ret"]
    vol = ind["vol"]
    dist_to_ma = ind["dist_to_ma"]

    threshold = -k_entry * vol * np.sqrt(ret_n)

    raw_entry = (cum_ret < threshold) & (dist_to_ma < -1.0)
    raw_entry = raw_entry.fillna(False)

    cross_above_ma = (close > ind["ma"]) & (close.shift(1) <= ind["ma"].shift(1))
    cross_above_ma = cross_above_ma.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if cross_above_ma.iloc[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits