import pandas as pd
import numpy as np

PARAM_SPACE = {
    "anchor_n": (30, 150, "int"),
    "persist_n": (2, 15, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, anchor_n, persist_n, hold_max):
    close = df["close"]
    high = df["high"]

    sma_anchor = close.rolling(anchor_n).mean()
    above_anchor = close > sma_anchor
    persist_count = above_anchor.rolling(persist_n).sum()
    persist_ok = persist_count >= persist_n

    prev_close = close.shift(1)
    prev2_close = close.shift(2)
    shallow_pullback = prev_close < prev2_close

    prev_high = high.shift(1)
    resumption = close > prev_high

    out = pd.DataFrame(index=df.index)
    out["sma_anchor"] = sma_anchor
    out["above_anchor"] = above_anchor.astype(float)
    out["persist_count"] = persist_count
    out["persist_ok"] = persist_ok.astype(float)
    out["shallow_pullback"] = shallow_pullback.astype(float)
    out["resumption"] = resumption.astype(float)
    out["dist_to_anchor"] = close - sma_anchor

    return out


def generate_signals(df, anchor_n, persist_n, hold_max):
    ind = indicators(df, anchor_n, persist_n, hold_max)

    entries_raw = (
        (ind["persist_ok"] > 0)
        & (ind["shallow_pullback"] > 0)
        & (ind["resumption"] > 0)
    ).fillna(False)

    below_anchor = (df["close"] < ind["sma_anchor"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entries_arr = entries_raw.to_numpy()
    exit_signal_arr = below_anchor.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if exit_signal_arr[i] or bars_in_pos >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits