import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "slow_ma": (40, 120, "int"),
    "fast_ma": (10, 40, "int"),
    "atr_len": (7, 28, "int"),
    "pullback_k": (0.3, 2.5, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, slow_ma, fast_ma, atr_len, pullback_k, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_slow = close.rolling(slow_ma).mean()
    sma_fast = close.rolling(fast_ma).mean()

    slow_ma_half = max(int(slow_ma // 2), 1)
    sma_slow_lag = sma_slow.shift(slow_ma_half)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    pullback_dist = sma_fast - close
    pullback_threshold = pullback_k * atr

    rolling_low_slow = low.rolling(slow_ma).min()

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_fast"] = sma_fast
    out["sma_slow_lag"] = sma_slow_lag
    out["atr"] = atr
    out["pullback_dist"] = pullback_dist
    out["pullback_threshold"] = pullback_threshold
    out["rolling_low_slow"] = rolling_low_slow
    return out


def generate_signals(df, slow_ma, fast_ma, atr_len, pullback_k, hold_max):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, slow_ma, fast_ma, atr_len, pullback_k, hold_max)

    uptrend = (close > ind["sma_slow"]) & (ind["sma_slow"] > ind["sma_slow_lag"])
    pullback = ind["pullback_dist"] > ind["pullback_threshold"]
    no_breakdown = low > ind["rolling_low_slow"].shift(1)

    valid = ind["sma_slow"].notna() & ind["sma_fast"].notna() & ind["atr"].notna() & ind["sma_slow_lag"].notna()

    entries = uptrend & pullback & no_breakdown & valid
    entries = entries.fillna(False)

    recovered = close > ind["sma_fast"]
    recovered = recovered.fillna(False)

    exits = pd.Series(False, index=df.index)
    bars_since_entry = None
    in_position = False
    entry_idx = -1

    entries_arr = entries.to_numpy()
    recovered_arr = recovered.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held = i - entry_idx
            if recovered_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits