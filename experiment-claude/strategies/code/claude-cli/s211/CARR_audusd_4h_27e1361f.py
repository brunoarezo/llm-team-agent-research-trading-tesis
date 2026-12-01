import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_n": (5, 30, "int"),
    "slow_n": (30, 120, "int"),
    "atr_n": (5, 30, "int"),
    "atr_mult": (0.5, 3.0, "float"),
    "hold_bars": (3, 40, "int"),
}


def indicators(df, fast_n, slow_n, atr_n, atr_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_fast = close.rolling(fast_n).mean()
    sma_slow = close.rolling(slow_n).mean()

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    range_prev = (high - low).shift(1)
    atr_threshold = atr_mult * atr

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["atr"] = atr
    out["range_prev"] = range_prev
    out["atr_threshold"] = atr_threshold
    return out


def generate_signals(df, fast_n, slow_n, atr_n, atr_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_fast = close.rolling(fast_n).mean()
    sma_slow = close.rolling(slow_n).mean()

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    range_prev = (high - low).shift(1)
    atr_threshold = atr_mult * atr

    sma_fast_prev = sma_fast.shift(1)
    close_prev = close.shift(1)

    structure_up = close > sma_slow
    was_below_fast = close_prev < sma_fast_prev
    crosses_above_fast = close >= sma_fast
    shallow_pullback = range_prev < atr_threshold

    entries = structure_up & was_below_fast & crosses_above_fast & shallow_pullback
    entries = entries.fillna(False)

    structure_broken = close < sma_slow
    structure_broken = structure_broken.fillna(False)

    # Salida por tiempo: cuenta barras desde cada entrada usando un contador
    # que se reinicia en cada nueva entrada y crece mientras no haya entrada.
    entry_idx = pd.Series(np.where(entries.values, np.arange(len(df)), np.nan), index=df.index)
    entry_idx = entry_idx.ffill()
    bar_pos = pd.Series(np.arange(len(df)), index=df.index)
    bars_since_entry = bar_pos - entry_idx
    time_exit = (bars_since_entry >= hold_bars) & entry_idx.notna()

    exits = (structure_broken | time_exit).fillna(False)

    return entries, exits