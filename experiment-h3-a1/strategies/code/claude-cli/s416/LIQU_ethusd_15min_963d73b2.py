import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_sigma": (15, 120, "int"),
    "k_sigma": (1.5, 3.5, "float"),
    "mult_vol": (1.0, 2.5, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, ventana_sigma, k_sigma, mult_vol, hold_max):
    eps = 1e-12

    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    log_ret = np.log(close / close.shift(1))

    sigma = log_ret.rolling(ventana_sigma).std()
    vol_median = volume.rolling(ventana_sigma).median()
    sma_close = close.rolling(ventana_sigma).mean()

    range_hl = high - low
    close_pos = (close - low) / (range_hl + eps)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sigma"] = sigma
    out["vol_median"] = vol_median
    out["sma_close"] = sma_close
    out["close_pos"] = close_pos
    out["drop_score"] = log_ret / (sigma + eps)
    out["vol_ratio"] = volume / (vol_median + eps)

    return out


def generate_signals(df, ventana_sigma, k_sigma, mult_vol, hold_max):
    ind = indicators(df, ventana_sigma, k_sigma, mult_vol, hold_max)

    log_ret = ind["log_ret"]
    sigma = ind["sigma"]
    vol_ratio = ind["vol_ratio"]
    close_pos = ind["close_pos"]
    sma_close = ind["sma_close"]

    close = df["close"]

    cond_drop = log_ret < (-k_sigma * sigma)
    cond_vol = vol_ratio > mult_vol
    cond_tail = close_pos < 0.35

    entries = cond_drop & cond_vol & cond_tail
    entries = entries.fillna(False)

    valid = sigma.notna() & sma_close.notna()
    entries = entries & valid

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            cond_recover = close.iloc[i] > sma_close.iloc[i] if pd.notna(sma_close.iloc[i]) else False
            cond_time = bars_held >= hold_max
            if cond_recover or cond_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                continue

        if (not in_position) and entries.iloc[i]:
            in_position = True
            entry_idx = i

    return entries, exits