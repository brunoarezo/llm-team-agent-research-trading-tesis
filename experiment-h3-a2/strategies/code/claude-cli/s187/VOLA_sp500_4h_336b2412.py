import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 40, "int"),
    "vol_mult": (1.2, 2.5, "float"),
    "median_n": (150, 350, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, vol_n, vol_mult, median_n, hold_max):
    log_ret = np.log(df["close"] / df["close"].shift(1))

    rv = log_ret.rolling(vol_n).std()
    rv_median_long = rv.rolling(median_n).median()
    vol_median_short = df["volume"].rolling(vol_n).median()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rv"] = rv
    out["rv_median_long"] = rv_median_long
    out["rv_threshold"] = rv_median_long * vol_mult
    out["volume"] = df["volume"]
    out["vol_median_short"] = vol_median_short
    out["range_expansion"] = rv > out["rv_threshold"]
    out["activity_decline"] = df["volume"] < vol_median_short
    out["panic_bar"] = df["close"] < df["open"]

    return out


def generate_signals(df, vol_n, vol_mult, median_n, hold_max):
    ind = indicators(df, vol_n, vol_mult, median_n, hold_max)

    entries_raw = (
        ind["range_expansion"]
        & ind["activity_decline"]
        & ind["panic_bar"]
    ).fillna(False)

    rv = ind["rv"]
    rv_median_long = ind["rv_median_long"]
    rv_below_median = (rv < rv_median_long).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entries_arr = entries_raw.values
    exit_cond_arr = rv_below_median.values

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if exit_cond_arr[i] or bars_in_pos >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits