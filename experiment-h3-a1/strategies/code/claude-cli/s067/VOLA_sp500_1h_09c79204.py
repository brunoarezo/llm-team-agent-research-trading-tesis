import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "mult": (1.2, 3.0, "float"),
    "ma_n": (10, 60, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "hold_max": (3, 30, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n).mean()


def indicators(df, atr_n, mult, ma_n, stop_atr, hold_max):
    atr = _atr(df, atr_n)
    atr_prev = atr.shift(1)
    bar_range = df["high"] - df["low"]
    mid_point = (df["high"] + df["low"]) / 2.0
    ma = df["close"].rolling(ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["bar_range"] = bar_range
    out["range_ratio"] = bar_range / atr_prev
    out["mid_point"] = mid_point
    out["close_below_mid"] = df["close"] < mid_point
    out["ma"] = ma
    out["close_below_ma"] = df["close"] < ma
    return out


def generate_signals(df, atr_n, mult, ma_n, stop_atr, hold_max):
    ind = indicators(df, atr_n, mult, ma_n, stop_atr, hold_max)

    expanded_range = ind["bar_range"] > (mult * ind["atr_prev"])
    weak_close = ind["close_below_mid"]
    below_ma = ind["close_below_ma"]

    entries = expanded_range & weak_close & below_ma
    entries = entries.fillna(False)

    close = df["close"]
    ma = ind["ma"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_price = np.nan
    bars_held = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    ma_arr = ma.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_pos:
            bars_held += 1
            price = close_arr[i]
            ma_val = ma_arr[i]
            stop_level = entry_price - stop_atr * ind["atr_prev"].iloc[i] if not np.isnan(ind["atr_prev"].iloc[i]) else np.nan

            should_exit = False
            if not np.isnan(ma_val) and price > ma_val:
                should_exit = True
            if bars_held >= hold_max:
                should_exit = True
            if not np.isnan(stop_level) and price < stop_level:
                should_exit = True

            if should_exit:
                exits_arr[i] = True
                in_pos = False
                entry_price = np.nan
                bars_held = 0
        else:
            if entries_arr[i]:
                in_pos = True
                entry_price = close_arr[i]
                bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits