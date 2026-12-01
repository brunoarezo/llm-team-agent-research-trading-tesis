import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bars": (3, 12, "int"),
    "atr_n": (7, 30, "int"),
    "k": (1.0, 4.0, "float"),
    "exit_ma": (5, 40, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_bars, atr_n, k, exit_ma, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    r = (close - close.shift(n_bars)) / atr

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    exit_sma = close.rolling(exit_ma, min_periods=exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["r"] = r
    out["close_pos_in_range"] = close_pos_in_range
    out["exit_sma"] = exit_sma
    return out


def generate_signals(df, n_bars, atr_n, k, exit_ma, hold_max):
    ind = indicators(df, n_bars, atr_n, k, exit_ma, hold_max)
    close = df["close"]

    r = ind["r"]
    close_pos_in_range = ind["close_pos_in_range"]
    exit_sma = ind["exit_sma"]

    oversold = r < -k
    stopped_falling = close_pos_in_range > 0.25

    entries = (oversold & stopped_falling).fillna(False)

    above_ma = (close > exit_sma).fillna(False)

    bars_since_entry = pd.Series(np.nan, index=df.index)
    last_entry_idx = None
    bars_since_vals = np.full(len(df), np.inf)
    entry_positions = np.flatnonzero(entries.to_numpy())
    entry_ptr = 0
    current_entry_pos = -1
    for i in range(len(df)):
        if entry_ptr < len(entry_positions) and entry_positions[entry_ptr] == i:
            current_entry_pos = i
            entry_ptr += 1
        if current_entry_pos >= 0:
            bars_since_vals[i] = i - current_entry_pos
    bars_since_entry = pd.Series(bars_since_vals, index=df.index)

    hold_expired = bars_since_entry >= hold_max

    exits = (above_ma | hold_expired).fillna(False)
    exits = exits & (~entries)

    return entries, exits