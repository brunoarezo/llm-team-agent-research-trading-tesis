import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_entry": (8.0, 20.0, "float"),
    "trail_atr": (6.0, 16.0, "float"),
    "atr_len": (48, 96, "int"),
}


def _atr(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()
    return atr


def indicators(df, k_entry, trail_atr, atr_len):
    close = df["close"]
    n = 720

    sma = close.rolling(window=n, min_periods=n).mean()
    atr = _atr(df, atr_len)

    dist = close - sma
    threshold = k_entry * atr

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["dist"] = dist
    out["threshold"] = threshold
    out["state_long"] = dist >= threshold
    return out


def generate_signals(df, k_entry, trail_atr, atr_len):
    close = df["close"]
    n = 720

    sma = close.rolling(window=n, min_periods=n).mean()
    atr = _atr(df, atr_len)

    dist = close - sma
    state_long = dist >= (k_entry * atr)
    state_long = state_long.fillna(False)

    valid = sma.notna() & atr.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    max_close = -np.inf

    close_vals = close.values
    atr_vals = atr.values
    state_vals = state_long.values
    valid_vals = valid.values

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if not in_position:
            if valid_vals[i] and state_vals[i]:
                entries_arr[i] = True
                in_position = True
                max_close = close_vals[i]
        else:
            if close_vals[i] > max_close:
                max_close = close_vals[i]
            cur_atr = atr_vals[i]
            if cur_atr == cur_atr:  # not NaN
                stop_level = max_close - trail_atr * cur_atr
                if close_vals[i] <= stop_level:
                    exits_arr[i] = True
                    in_position = False
                    max_close = -np.inf

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits