import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 40, "int"),
    "k": (0.5, 2.5, "float"),
    "pct_bajo": (0.1, 0.5, "float"),
    "ma_n": (10, 60, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, vol_n, k, pct_bajo, ma_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    vol = ret.rolling(vol_n).std()

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    ma = close.rolling(ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol"] = vol
    out["close_pos"] = close_pos
    out["ma"] = ma
    out["threshold"] = -k * vol
    return out


def generate_signals(df, vol_n, k, pct_bajo, ma_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    vol = ret.rolling(vol_n).std()

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    ma = close.rolling(ma_n).mean()

    cond_caida = ret < (-k * vol)
    cond_pos = close_pos <= pct_bajo
    cond_ma = close < ma

    entry_signal = cond_caida & cond_pos & cond_ma
    entry_signal = entry_signal.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    entry_high = np.nan

    idx = df.index
    for i in range(len(idx)):
        if not in_position:
            if entry_signal.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
                entry_high = high.iloc[i]
        else:
            bars_in_pos += 1
            if close.iloc[i] > entry_high or bars_in_pos >= hold_max:
                exits.iloc[i] = True
                in_position = False
                entry_high = np.nan
                bars_in_pos = 0

    return entries, exits