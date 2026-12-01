import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_ratio": (0.4, 1.0, "float"),
    "drop_atr": (0.3, 2.0, "float"),
    "atr_n": (5, 30, "int"),
    "max_hold": (2, 20, "int"),
}


def indicators(df, range_ratio, drop_atr, atr_n, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    close_down_1 = close < close.shift(1)
    close_down_2 = close.shift(1) < close.shift(2)
    two_bar_down = close_down_1 & close_down_2

    range_last = bar_range
    range_prev = bar_range.shift(1)
    range_contraction_ratio = range_last / range_prev

    drop_amount = close.shift(2) - close
    drop_in_atr = drop_amount / atr

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["atr"] = atr
    out["two_bar_down"] = two_bar_down.astype(float)
    out["range_contraction_ratio"] = range_contraction_ratio
    out["drop_in_atr"] = drop_in_atr
    out["entry_high"] = high

    return out


def generate_signals(df, range_ratio, drop_atr, atr_n, max_hold):
    ind = indicators(df, range_ratio, drop_atr, atr_n, max_hold)

    two_bar_down = ind["two_bar_down"] == 1.0
    contraction_ok = ind["range_contraction_ratio"] < range_ratio
    drop_ok = ind["drop_in_atr"] >= drop_atr

    entries = two_bar_down & contraction_ok & drop_ok
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_target = ind["entry_high"]
    close = df["close"]

    entry_idx_list = np.where(entries.values)[0]

    for entry_pos in entry_idx_list:
        target_level = entry_target.iloc[entry_pos]
        exit_pos = None
        max_scan = min(entry_pos + max_hold, n - 1)
        for j in range(entry_pos + 1, max_scan + 1):
            if close.iloc[j] > target_level:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = max_scan
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits