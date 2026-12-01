import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_lenta": (80, 250, "int"),
    "ma_rapida": (10, 40, "int"),
    "pull_n": (3, 15, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_lenta, ma_rapida, pull_n, hold_max):
    close = df["close"]

    sma_slow = close.rolling(ma_lenta).mean()
    sma_fast = close.rolling(ma_rapida).mean()

    uptrend = sma_slow < close
    below_fast = close < sma_fast

    pull_low = close.rolling(pull_n).min()
    pull_stalled = close > pull_low.shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_fast"] = sma_fast
    out["uptrend"] = uptrend.astype(float)
    out["below_fast"] = below_fast.astype(float)
    out["pull_low_prev"] = pull_low.shift(1)
    out["pull_stalled"] = pull_stalled.astype(float)

    return out


def generate_signals(df, ma_lenta, ma_rapida, pull_n, hold_max):
    close = df["close"]

    sma_slow = close.rolling(ma_lenta).mean()
    sma_fast = close.rolling(ma_rapida).mean()

    uptrend = sma_slow < close
    below_fast = close < sma_fast

    pull_low_prev = close.rolling(pull_n).min().shift(1)
    pull_stalled = close > pull_low_prev

    entries = (uptrend & below_fast & pull_stalled).fillna(False)

    above_fast = close > sma_fast

    exits = pd.Series(False, index=df.index)
    bars_in_pos = 0
    in_pos = False

    entries_arr = entries.to_numpy()
    above_fast_arr = above_fast.fillna(False).to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_pos:
            bars_in_pos += 1
            if above_fast_arr[i] or bars_in_pos >= hold_max:
                exits_arr[i] = True
                in_pos = False
                bars_in_pos = 0
        if not in_pos and entries_arr[i]:
            in_pos = True
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits