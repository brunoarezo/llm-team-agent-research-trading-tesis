import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_range": (10, 60, "int"),
    "comp_mult": (0.4, 0.9, "float"),
    "n_break": (5, 40, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, n_range, comp_mult, n_break, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    median_range = tr.rolling(n_range, min_periods=n_range).median().shift(1)
    last_range = tr.shift(1)

    is_compressed = last_range < (comp_mult * median_range)
    compressed_recent = is_compressed.shift(1).fillna(False) | is_compressed.shift(2).fillna(False)

    upper_break = high.shift(1).rolling(n_break, min_periods=n_break).max()
    lower_break = low.shift(1).rolling(n_break, min_periods=n_break).min()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["median_range"] = median_range
    out["is_compressed"] = is_compressed.astype(float)
    out["compressed_recent"] = compressed_recent.astype(float)
    out["upper_break"] = upper_break
    out["lower_break"] = lower_break
    return out


def generate_signals(df, n_range, comp_mult, n_break, hold_bars):
    ind = indicators(df, n_range, comp_mult, n_break, hold_bars)
    close = df["close"]

    breakout_up = close > ind["upper_break"]
    breakout_down = close < ind["lower_break"]
    compressed_recent = ind["compressed_recent"].astype(bool)

    raw_entries = breakout_up & compressed_recent
    raw_entries = raw_entries.fillna(False)
    raw_exits_break = breakout_down.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    idx = df.index
    for i in range(len(idx)):
        if not in_position:
            if raw_entries.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if raw_exits_break.iloc[i] or bars_in_position >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits