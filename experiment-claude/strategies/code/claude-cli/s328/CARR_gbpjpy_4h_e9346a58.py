import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (80, 250, "int"),
    "ma_corto": (10, 40, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, ma_largo, ma_corto, hold_max):
    close = df["close"]
    sma_largo = close.shift(1).rolling(ma_largo).mean()
    sma_corto = close.shift(1).rolling(ma_corto).mean()

    uptrend = close > sma_largo
    pullback = close < sma_corto

    open_ = df["open"]
    low_prev = df["low"].shift(1)
    giro = (close > open_) | (close > low_prev)

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_corto"] = sma_corto
    out["uptrend"] = uptrend.astype(float)
    out["pullback"] = pullback.astype(float)
    out["giro"] = giro.astype(float)
    return out


def generate_signals(df, ma_largo, ma_corto, hold_max):
    close = df["close"]
    open_ = df["open"]
    low_prev = df["low"].shift(1)

    sma_largo = close.shift(1).rolling(ma_largo).mean()
    sma_corto = close.shift(1).rolling(ma_corto).mean()

    uptrend = close > sma_largo
    pullback = close < sma_corto
    giro = (close > open_) | (close > low_prev)

    entries = uptrend & pullback & giro
    entries = entries.fillna(False)

    exit_condition = (close > sma_corto) | (close < sma_largo)
    exit_condition = exit_condition.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    exit_arr = exit_condition.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        elif entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits