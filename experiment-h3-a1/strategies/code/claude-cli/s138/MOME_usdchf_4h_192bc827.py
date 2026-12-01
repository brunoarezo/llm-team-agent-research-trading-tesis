import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_fast_n": (5, 30, "int"),
    "ema_slow_n": (20, 80, "int"),
    "atr_n": (7, 30, "int"),
    "atr_mult": (0.1, 1.5, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, ema_fast_n, ema_slow_n, atr_n, atr_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ema_fast = close.ewm(span=ema_fast_n, adjust=False).mean()
    ema_slow = close.ewm(span=ema_slow_n, adjust=False).mean()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    ema_gap = ema_fast - ema_slow
    displacement = ema_gap / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ema_fast"] = ema_fast
    out["ema_slow"] = ema_slow
    out["atr"] = atr
    out["ema_gap"] = ema_gap
    out["displacement"] = displacement
    return out


def generate_signals(df, ema_fast_n, ema_slow_n, atr_n, atr_mult, hold_max):
    ind = indicators(df, ema_fast_n, ema_slow_n, atr_n, atr_mult, hold_max)
    close = df["close"]

    ema_fast = ind["ema_fast"]
    ema_slow = ind["ema_slow"]
    displacement = ind["displacement"]

    trend_up = ema_fast > ema_slow
    strong_displacement = displacement > atr_mult
    price_above_fast = close > ema_fast

    entries = (trend_up & strong_displacement & price_above_fast).fillna(False)

    close_below_fast = (close < ema_fast).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_signal_arr = close_below_fast.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_signal_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits