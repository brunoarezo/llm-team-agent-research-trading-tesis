import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_lento": (80, 260, "int"),
    "ma_rapido": (10, 45, "int"),
    "pull_n": (3, 12, "int"),
    "atr_n": (7, 21, "int"),
    "hold_max": (30, 180, "int"),
}


def indicators(df, ma_lento, ma_rapido, pull_n, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_slow = close.rolling(ma_lento).mean()
    sma_fast = close.rolling(ma_rapido).mean()

    low_min_pull = low.rolling(pull_n).min()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_short = tr.rolling(atr_n).mean()
    atr_long = tr.rolling(4 * atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_fast"] = sma_fast
    out["low_min_pull"] = low_min_pull
    out["atr_short"] = atr_short
    out["atr_long"] = atr_long
    out["atr_ratio"] = atr_short / atr_long
    return out


def generate_signals(df, ma_lento, ma_rapido, pull_n, atr_n, hold_max):
    close = df["close"]
    ind = indicators(df, ma_lento, ma_rapido, pull_n, atr_n, hold_max)

    trend_up = close > ind["sma_slow"]
    pullback_done = (ind["low_min_pull"] < ind["sma_fast"]) & (close > ind["sma_fast"])
    vol_ok = ind["atr_short"] <= ind["atr_long"] * 1.8

    entries = (trend_up & pullback_done & vol_ok).fillna(False)

    below_fast = close < ind["sma_fast"]
    trend_break = below_fast & below_fast.shift(1).fillna(False)
    trend_break = trend_break.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    trend_break_arr = trend_break.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if trend_break_arr[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits