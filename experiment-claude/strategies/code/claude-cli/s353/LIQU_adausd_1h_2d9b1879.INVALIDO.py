import pandas as pd
import numpy as np

PARAM_SPACE = {
    "look_len": (10, 60, "int"),
    "vol_len": (10, 60, "int"),
    "k": (0.5, 4.0, "float"),
    "ma_len": (5, 50, "int"),
    "hold_max": (3, 48, "int"),
}


def indicators(df, look_len, vol_len, k, ma_len, hold_max):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(vol_len).std()

    roll_max_close = close.shift(1).rolling(look_len).max()
    drawdown = roll_max_close - close
    threshold = k * vol * np.sqrt(look_len)

    ma = close.rolling(ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol"] = vol
    out["roll_max_close"] = roll_max_close
    out["drawdown"] = drawdown
    out["threshold"] = threshold
    out["ma"] = ma
    return out


def generate_signals(df, look_len, vol_len, k, ma_len, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, look_len, vol_len, k, ma_len, hold_max)

    extreme_drop = ind["drawdown"] > ind["threshold"]
    absorption = close > open_

    raw_entry = extreme_drop & absorption
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if i > 0 and raw_entry.iloc[i - 1]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            ma_val = ind["ma"].iloc[i]
            c = close.iloc[i]
            recovered = (not np.isnan(ma_val)) and (c >= ma_val)
            timed_out = (i - entry_idx) >= hold_max
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False

    return entries, exits