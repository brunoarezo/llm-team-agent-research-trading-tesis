import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_caida": (5, 30, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "mult_vol": (1.2, 4.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_caida, k_sigma, mult_vol, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret1 = close.pct_change()
    ret_n = close.pct_change(n_caida)

    std_ret_n = ret_n.rolling(500, min_periods=n_caida * 2).std()

    vol_median = volume.rolling(96, min_periods=20).median()
    vol_ratio = volume / vol_median

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    sma_n = close.rolling(n_caida, min_periods=n_caida).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["std_ret_n"] = std_ret_n
    out["threshold"] = -k_sigma * std_ret_n
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["sma_n"] = sma_n
    return out


def generate_signals(df, n_caida, k_sigma, mult_vol, hold_max):
    ind = indicators(df, n_caida, k_sigma, mult_vol, hold_max)
    close = df["close"]

    cond_caida = ind["ret_n"] < ind["threshold"]
    cond_vol = ind["vol_ratio"] > mult_vol
    cond_pos = ind["close_pos"] < (1.0 / 3.0)

    valid = ind["std_ret_n"].notna() & ind["close_pos"].notna() & ind["sma_n"].notna()

    raw_entry = cond_caida & cond_vol & cond_pos & valid
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    in_position = False
    entry_idx = -1

    close_vals = close.to_numpy()
    sma_vals = ind["sma_n"].to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            sma_val = sma_vals[i]
            cond_exit_sma = (not np.isnan(sma_val)) and (close_vals[i] > sma_val)
            cond_exit_time = bars_held >= hold_max
            if cond_exit_sma or cond_exit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
        else:
            if i > 0 and raw_entry_vals[i - 1]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits