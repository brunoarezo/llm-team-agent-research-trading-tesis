import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 40, "int"),
    "k": (1.3, 3.0, "float"),
    "exhaust_frac": (0.2, 0.45, "float"),
    "hold_max": (3, 15, "int"),
}


def indicators(df, n, k, exhaust_frac, hold_max):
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

    tr_median = tr.rolling(window=n, min_periods=n).median()
    ma = close.rolling(window=n, min_periods=n).mean()

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["tr_median"] = tr_median
    out["ma"] = ma
    out["close_pos_in_range"] = close_pos_in_range
    out["range_ratio"] = tr / tr_median
    return out


def generate_signals(df, n, k, exhaust_frac, hold_max):
    ind = indicators(df, n, k, exhaust_frac, hold_max)

    close = df["close"]

    expansion = ind["range_ratio"] > k
    exhaustion = ind["close_pos_in_range"] <= exhaust_frac
    below_ma = close < ind["ma"]

    raw_entry = expansion & exhaustion & below_ma
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_idx = df.index.get_indexer([df.index[0]])[0] if len(df.index) else 0
    idx_list = df.index

    ma = ind["ma"]

    for i in range(len(idx_list)):
        current_idx = idx_list[i]

        if in_position:
            bars_held += 1
            close_above_ma = (
                pd.notna(ma.iloc[i]) and close.iloc[i] > ma.iloc[i]
            )
            if close_above_ma or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if i > 0 and bool(raw_entry.iloc[i - 1]):
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits