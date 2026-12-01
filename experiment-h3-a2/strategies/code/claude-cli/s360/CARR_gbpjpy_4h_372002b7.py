import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (3, 15, "int"),
    "n": (10, 60, "int"),
    "atr_mult": (0.1, 2.0, "float"),
    "m": (10, 80, "int"),
    "hold_bars": (5, 40, "int"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, k, n, atr_mult, m, hold_bars):
    close = df["close"]

    close_k_ago = close.shift(k)
    atr_n = _atr(df, n)
    low_n = df["low"].rolling(n, min_periods=n).min()
    high_k_prev = df["high"].shift(1).rolling(k, min_periods=k).max()
    sma_m = close.rolling(m, min_periods=m).mean()

    structure_floor = low_n + atr_mult * atr_n

    out = pd.DataFrame(index=df.index)
    out["close_k_ago"] = close_k_ago
    out["atr_n"] = atr_n
    out["low_n"] = low_n
    out["structure_floor"] = structure_floor
    out["high_k_prev"] = high_k_prev
    out["sma_m"] = sma_m
    out["pullback"] = close < close_k_ago
    out["structure_intact"] = close > structure_floor
    out["carry_side"] = close > sma_m

    return out


def generate_signals(df, k, n, atr_mult, m, hold_bars):
    ind = indicators(df, k, n, atr_mult, m, hold_bars)
    close = df["close"]

    valid = ind["close_k_ago"].notna() & ind["atr_n"].notna() & \
        ind["low_n"].notna() & ind["sma_m"].notna() & ind["high_k_prev"].notna()

    entries_raw = (
        ind["pullback"] &
        ind["structure_intact"] &
        ind["carry_side"] &
        valid
    )

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    high_k_prev_at_entry = np.nan
    low_n_at_entry = np.nan

    close_vals = close.values
    low_n_vals = ind["low_n"].values
    high_k_prev_vals = ind["high_k_prev"].values
    entries_raw_vals = entries_raw.values

    for i in range(n_bars):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                high_k_prev_at_entry = high_k_prev_vals[i]
                low_n_at_entry = low_n_vals[i]
        else:
            bars_held = i - entry_idx
            breakout = (not np.isnan(high_k_prev_at_entry)) and close_vals[i] > high_k_prev_at_entry
            structure_break = (not np.isnan(low_n_at_entry)) and close_vals[i] < low_n_at_entry
            timeout = bars_held >= hold_bars

            if breakout or structure_break or timeout:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                high_k_prev_at_entry = np.nan
                low_n_at_entry = np.nan

    return entries, exits