import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_ma": (10, 40, "int"),
    "slow_ma": (60, 220, "int"),
    "pullback_atr": (0.5, 3.0, "float"),
    "atr_period": (7, 28, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, fast_ma, slow_ma, pullback_atr, atr_period, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(fast_ma).mean()
    sma_slow = close.rolling(slow_ma).mean()
    sma_slow_prev = sma_slow.shift(slow_ma)

    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    deviation = (sma_fast - close) / atr

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["sma_slow_prev"] = sma_slow_prev
    out["prev_close"] = prev_close
    out["atr"] = atr
    out["deviation_atr"] = deviation
    return out


def generate_signals(df, fast_ma, slow_ma, pullback_atr, atr_period, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(fast_ma).mean()
    sma_slow = close.rolling(slow_ma).mean()
    sma_slow_prev = sma_slow.shift(slow_ma)

    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    uptrend_structure = (prev_close > sma_slow) & (sma_slow > sma_slow_prev)
    pullback_condition = (close < (sma_fast - pullback_atr * atr))

    entries_raw = uptrend_structure & pullback_condition
    entries_raw = entries_raw.fillna(False)

    exit_reversion = close >= sma_fast
    exit_invalidation = close < sma_slow
    exit_signal_raw = (exit_reversion | exit_invalidation).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entries_arr = entries_raw.to_numpy()
    exit_arr = exit_signal_raw.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_arr[i] or bars_in_position >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits