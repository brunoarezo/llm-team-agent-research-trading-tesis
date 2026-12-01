import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "m_ma": (10, 60, "int"),
    "k_mult": (0.5, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_atr, m_ma, k_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    ma = close.rolling(window=m_ma, min_periods=m_ma).mean()

    distance = ma - close
    threshold = k_mult * atr
    reversal_bar = close > df["open"]

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ma"] = ma
    out["distance"] = distance
    out["threshold"] = threshold
    out["reversal_bar"] = reversal_bar.astype(float)

    return out


def generate_signals(df, n_atr, m_ma, k_mult, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, n_atr, m_ma, k_mult, hold_max)
    ma = ind["ma"]
    distance = ind["distance"]
    threshold = ind["threshold"]

    valid = ma.notna() & threshold.notna()

    extended_down = (distance > threshold) & valid
    reversal_bar = close > open_

    entries = extended_down & reversal_bar

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    ma_arr = ma.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            touched_ma = (not np.isnan(ma_arr[i])) and (close_arr[i] >= ma_arr[i])
            if touched_ma or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    entries = entries & valid
    exits = exits & valid.reindex(exits.index, fill_value=False) | exits

    return entries.fillna(False), exits.fillna(False)