import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (15, 60, "int"),
    "n_slow": (60, 200, "int"),
    "atr_n": (7, 30, "int"),
    "k": (0.3, 2.5, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n_fast, n_slow, atr_n, k, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_fast = close.rolling(n_fast).mean()
    sma_slow = close.rolling(n_slow).mean()

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    regime_up = sma_fast > sma_slow
    pullback_level = sma_fast - k * atr
    pullback = close < pullback_level

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["atr"] = atr
    out["pullback_level"] = pullback_level
    out["regime_up"] = regime_up.astype(float)
    out["pullback"] = pullback.astype(float)
    return out


def generate_signals(df, n_fast, n_slow, atr_n, k, hold_max):
    ind = indicators(df, n_fast, n_slow, atr_n, k, hold_max)
    close = df["close"]

    regime_up = ind["regime_up"] > 0.5
    pullback = ind["pullback"] > 0.5
    sma_fast = ind["sma_fast"]

    valid = sma_fast.notna() & ind["sma_slow"].notna() & ind["atr"].notna()

    entries_raw = regime_up & pullback & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries_raw.to_numpy()
    regime_arr = regime_up.to_numpy()
    close_arr = close.to_numpy()
    sma_fast_arr = sma_fast.to_numpy()
    valid_arr = valid.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            resolved = valid_arr[i] and (close_arr[i] > sma_fast_arr[i])
            regime_broken = valid_arr[i] and (not regime_arr[i])
            timed_out = bars_in_trade >= hold_max
            if resolved or regime_broken or timed_out:
                exits_out[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits