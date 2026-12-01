import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_slow": (80, 300, "int"),
    "ma_fast": (10, 40, "int"),
    "k_entry": (0.5, 3.0, "float"),
    "atr_n": (7, 30, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, ma_slow, ma_fast, k_entry, atr_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_slow = close.rolling(ma_slow, min_periods=ma_slow).mean()
    sma_fast = close.rolling(ma_fast, min_periods=ma_fast).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    lower_band = sma_fast - k_entry * atr
    regime_intact = close > sma_slow

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["sma_fast"] = sma_fast
    out["atr"] = atr
    out["lower_band"] = lower_band
    out["regime_intact"] = regime_intact.astype(float)
    out["dist_to_band"] = close - lower_band
    return out


def generate_signals(df, ma_slow, ma_fast, k_entry, atr_n, hold_max):
    close = df["close"]
    ind = indicators(df, ma_slow, ma_fast, k_entry, atr_n, hold_max)

    regime_intact = ind["regime_intact"] > 0.5
    below_band = close < ind["lower_band"]

    valid = ind["sma_slow"].notna() & ind["sma_fast"].notna() & ind["atr"].notna()

    raw_entry = regime_intact & below_band & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    close_vals = close.values
    sma_fast_vals = ind["sma_fast"].values
    raw_entry_vals = raw_entry.values
    valid_vals = valid.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            recovered = valid_vals[i] and (close_vals[i] > sma_fast_vals[i])
            timed_out = bars_in_trade >= hold_max
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits