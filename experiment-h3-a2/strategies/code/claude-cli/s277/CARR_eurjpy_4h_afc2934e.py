import pandas as pd
import numpy as np

PARAM_SPACE = {
    "anchor_n": (100, 300, "int"),
    "persist_n": (2, 20, "int"),
    "range_n": (5, 30, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df, anchor_n, persist_n, range_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    anchor_ma = close.rolling(window=anchor_n, min_periods=anchor_n).mean()
    above_anchor = (close > anchor_ma).astype(float)
    persist_ok = above_anchor.rolling(window=persist_n, min_periods=persist_n).min()

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(window=range_n, min_periods=range_n).mean()
    atr_ref_window = 4 * range_n
    atr_median = atr.rolling(window=atr_ref_window, min_periods=atr_ref_window).median()
    range_contracted = (atr < atr_median).astype(float)

    out = pd.DataFrame(index=df.index)
    out["anchor_ma"] = anchor_ma
    out["above_anchor"] = above_anchor
    out["persist_ok"] = persist_ok
    out["true_range"] = true_range
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["range_contracted"] = range_contracted
    return out


def generate_signals(df, anchor_n, persist_n, range_n, hold_max):
    ind = indicators(df, anchor_n, persist_n, range_n, hold_max)

    close = df["close"]
    anchor_ma = ind["anchor_ma"]
    persist_ok = ind["persist_ok"] >= 1.0
    range_contracted = ind["range_contracted"] >= 1.0
    above_anchor_now = close > anchor_ma

    raw_entry = (above_anchor_now & persist_ok & range_contracted).fillna(False)
    lose_anchor = (close < anchor_ma).fillna(False)

    n = len(df)
    raw_entry_list = raw_entry.tolist()
    lose_anchor_list = lose_anchor.tolist()

    entry_flags = [False] * n
    exit_flags = [False] * n

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if lose_anchor_list[i] or bars_in_trade >= hold_max:
                exit_flags[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry_list[i]:
                entry_flags[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entry_flags, index=df.index, dtype=bool)
    exits = pd.Series(exit_flags, index=df.index, dtype=bool)
    return entries, exits