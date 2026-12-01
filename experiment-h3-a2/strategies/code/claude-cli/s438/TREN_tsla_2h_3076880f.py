import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "N": (2, 8, "int"),
    "k": (0.5, 2.5, "float"),
    "H": (1, 5, "int"),
    "atr_window": (10, 50, "int"),
    "stop_mult": (1.0, 3.0, "float"),
}


def _atr(df, atr_window):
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
    atr = tr.rolling(window=atr_window, min_periods=atr_window).mean()
    return atr


def indicators(df, N, k, H, atr_window, stop_mult):
    close = df["close"]

    atr = _atr(df, atr_window)
    sigma = atr / close

    ret_N = close / close.shift(N) - 1.0

    threshold = k * sigma * math.sqrt(N)

    ret_1 = close / close.shift(1) - 1.0
    stop_level = -stop_mult * sigma

    out = pd.DataFrame(
        {
            "atr": atr,
            "sigma": sigma,
            "ret_N": ret_N,
            "threshold": threshold,
            "ret_1": ret_1,
            "stop_level": stop_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, N, k, H, atr_window, stop_mult):
    ind = indicators(df, N, k, H, atr_window, stop_mult)

    ret_N = ind["ret_N"]
    threshold = ind["threshold"]
    ret_1 = ind["ret_1"]
    stop_level = ind["stop_level"]

    valid = ret_N.notna() & threshold.notna() & ret_1.notna() & stop_level.notna()

    raw_entry_signal = (ret_N > threshold) & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if raw_entry_signal.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            stop_triggered = bool(ret_1.iloc[i] < stop_level.iloc[i]) if not math.isnan(ret_1.iloc[i]) and not math.isnan(stop_level.iloc[i]) else False
            time_exit = bars_in_trade >= H

            if stop_triggered or time_exit:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits