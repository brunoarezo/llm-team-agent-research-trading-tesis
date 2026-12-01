import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rng_n": (10, 60, "int"),
    "exp_k": (1.2, 3.0, "float"),
    "close_pos_max": (0.15, 0.45, "float"),
    "ma_n": (5, 40, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, rng_n, exp_k, close_pos_max, ma_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rng = high - low
    rng_avg = rng.rolling(window=rng_n, min_periods=rng_n).mean()
    rng_ratio = rng / rng_avg

    close_pos = (close - low) / rng.replace(0, np.nan)

    is_bearish = close < open_

    ma_close = close.rolling(window=ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["rng"] = rng
    out["rng_avg"] = rng_avg
    out["rng_ratio"] = rng_ratio
    out["close_pos"] = close_pos
    out["is_bearish"] = is_bearish
    out["ma_close"] = ma_close
    return out


def generate_signals(df, rng_n, exp_k, close_pos_max, ma_n, hold_max):
    ind = indicators(df, rng_n, exp_k, close_pos_max, ma_n, hold_max)

    expansion = ind["rng_ratio"] > exp_k
    bearish = ind["is_bearish"]
    weak_close = ind["close_pos"] < close_pos_max

    raw_entry = expansion & bearish & weak_close
    raw_entry = raw_entry.fillna(False)

    close = df["close"]
    ma_recover = close > ind["ma_close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_vals = raw_entry.to_numpy()
    ma_recover_vals = ma_recover.fillna(False).to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if ma_recover_vals[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits