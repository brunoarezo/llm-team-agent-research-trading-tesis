import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_ma": (5, 30, "int"),
    "slow_ma": (20, 80, "int"),
    "atr_n": (7, 30, "int"),
    "vol_lb": (10, 60, "int"),
    "vol_mult": (0.8, 1.5, "float"),
}


def indicators(df, fast_ma, slow_ma, atr_n, vol_lb, vol_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_fast = close.rolling(fast_ma).mean()
    sma_slow = close.rolling(slow_ma).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    atr_norm = atr / close
    atr_norm_sma = atr_norm.rolling(vol_lb).mean()
    vol_threshold = atr_norm_sma * vol_mult

    struct_lb = max(int(slow_ma / 2), 1)
    struct_low = low.rolling(struct_lb).min()

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["atr"] = atr
    out["atr_norm"] = atr_norm
    out["atr_norm_sma"] = atr_norm_sma
    out["vol_threshold"] = vol_threshold
    out["struct_low"] = struct_low
    return out


def generate_signals(df, fast_ma, slow_ma, atr_n, vol_lb, vol_mult):
    ind = indicators(df, fast_ma, slow_ma, atr_n, vol_lb, vol_mult)

    sma_fast = ind["sma_fast"]
    sma_slow = ind["sma_slow"]
    atr_norm = ind["atr_norm"]
    vol_threshold = ind["vol_threshold"]
    struct_low = ind["struct_low"]

    cross_up = (sma_fast > sma_slow) & (sma_fast.shift(1) <= sma_slow.shift(1))
    cross_down = (sma_fast < sma_slow) & (sma_fast.shift(1) >= sma_slow.shift(1))

    expansion = atr_norm > vol_threshold

    entries = cross_up & expansion
    exits = cross_down | (df["close"] < struct_low)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits