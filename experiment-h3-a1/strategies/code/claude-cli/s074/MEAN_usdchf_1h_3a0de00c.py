import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (30, 200, "int"),
    "std_n": (10, 60, "int"),
    "k_entry": (1.0, 3.5, "float"),
    "mom_n": (2, 20, "int"),
    "hold_max": (5, 80, "int"),
}


def indicators(df, ma_n, std_n, k_entry, mom_n, hold_max):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    std = log_ret.rolling(std_n, min_periods=std_n).std()

    lower_band = ma - k_entry * std * close

    mom = close.pct_change(mom_n)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["std"] = std
    out["lower_band"] = lower_band
    out["mom"] = mom
    out["close"] = close

    return out


def generate_signals(df, ma_n, std_n, k_entry, mom_n, hold_max):
    ind = indicators(df, ma_n, std_n, k_entry, mom_n, hold_max)

    close = ind["close"]
    ma = ind["ma"]
    lower_band = ind["lower_band"]
    mom = ind["mom"]

    valid = ma.notna() & lower_band.notna() & mom.notna()

    raw_entry = (close < lower_band) & (mom < 0) & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    close_vals = close.values
    ma_vals = ma.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            recovered = (not math.isnan(ma_vals[i])) and (close_vals[i] >= ma_vals[i])
            timed_out = bars_in_pos >= hold_max
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0

    return entries, exits