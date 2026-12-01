import pandas as pd
import numpy as np

PARAM_SPACE = {
    "seq": (2, 5, "int"),
    "atr_period": (5, 30, "int"),
    "atr_mult": (0.8, 3.0, "float"),
    "closepos_thresh": (0.1, 0.4, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, seq, atr_period, atr_mult, closepos_thresh, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    rng = (high - low).replace(0, np.nan)
    closepos = (close - low) / rng

    is_down = (close < open_).astype(float)
    seq_down_count = is_down.rolling(seq, min_periods=seq).sum()

    seq_high = high.rolling(seq, min_periods=seq).max()
    seq_low = low.rolling(seq, min_periods=seq).min()
    seq_range = seq_high - seq_low

    seq_open = open_.shift(seq - 1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["closepos"] = closepos
    out["seq_down_count"] = seq_down_count
    out["seq_range"] = seq_range
    out["seq_open"] = seq_open
    out["range_ratio"] = seq_range / atr
    return out


def generate_signals(df, seq, atr_period, atr_mult, closepos_thresh, hold_max):
    ind = indicators(df, seq, atr_period, atr_mult, closepos_thresh, hold_max)
    close = df["close"].values
    n = len(df)

    entry_gate = (
        (ind["seq_down_count"] == seq)
        & (ind["closepos"] < closepos_thresh)
        & (ind["seq_range"] > atr_mult * ind["atr"])
    ).fillna(False).values

    seq_open = ind["seq_open"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_level = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if close[i] > entry_level or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                entry_level = np.nan
                bars_held = 0
        elif entry_gate[i] and not np.isnan(seq_open[i]):
            entries[i] = True
            in_position = True
            entry_level = seq_open[i]
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits