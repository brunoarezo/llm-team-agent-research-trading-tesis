import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (5, 30, "int"),
    "entry_k": (1.0, 3.5, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, ma_n, entry_k, hold_max):
    close = df["close"]

    sma = close.rolling(ma_n).mean()
    ret = close.pct_change()
    vol = ret.rolling(ma_n).std()

    denom = vol * close
    zscore = (close - sma) / denom.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["vol"] = vol
    out["zscore"] = zscore
    return out


def generate_signals(df, ma_n, entry_k, hold_max):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, ma_n, entry_k, hold_max)
    sma = ind["sma"]
    zscore = ind["zscore"]

    stopped_making_lows = close > low

    entry_condition = (zscore < -entry_k) & stopped_making_lows

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entry_valid = entry_condition.to_numpy()
    cross_up = (close > sma).to_numpy()
    valid_row = (~sma.isna() & ~zscore.isna()).to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if valid_row[i] and entry_valid[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if cross_up[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits