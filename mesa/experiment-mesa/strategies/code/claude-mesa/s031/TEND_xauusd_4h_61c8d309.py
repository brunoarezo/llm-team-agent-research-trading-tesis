import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "m": (4, 12, "int"),
    "w": (20, 60, "int"),
    "q": (0.5, 0.8, "float"),
    "h": (6, 20, "int"),
}


def indicators(df, m, w, q, h):
    low = df["low"]
    high = df["high"]
    close = df["close"]

    block_min = low.rolling(window=m).min()
    prev_block_min = block_min.shift(m)

    range_high = high.rolling(window=w).max()
    range_low = low.rolling(window=w).min()
    threshold = range_low + q * (range_high - range_low)

    out = pd.DataFrame(index=df.index)
    out["block_min"] = block_min
    out["prev_block_min"] = prev_block_min
    out["range_high"] = range_high
    out["range_low"] = range_low
    out["threshold"] = threshold
    out["is_midnight"] = df.index.hour == 0
    return out


def generate_signals(df, m, w, q, h):
    ind = indicators(df, m, w, q, h)

    block_min = ind["block_min"]
    prev_block_min = ind["prev_block_min"]
    threshold = ind["threshold"]
    close = df["close"]
    is_midnight = ind["is_midnight"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cond_ascend = block_min > prev_block_min
    cond_strength = close >= threshold
    raw_signal = cond_ascend & cond_strength & block_min.notna() & prev_block_min.notna() & threshold.notna()

    in_position = False
    entry_idx = -1
    entry_block_min = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_condition = False

            if bars_held >= h:
                exit_condition = True
            elif close.iloc[i] < entry_block_min:
                exit_condition = True

            if exit_condition:
                if is_midnight.iloc[i]:
                    # defer exit to next operable bar (not midnight)
                    pass
                else:
                    exits.iloc[i] = True
                    in_position = False
                    bars_held = 0
                    entry_block_min = np.nan
            continue

        # not in position: check entry
        if raw_signal.iloc[i] and not is_midnight.iloc[i]:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0
            entry_block_min = block_min.iloc[i]

    # ensure deferred exits actually happen (if still open and later midnight
    # bars occur consecutively, close at first non-midnight bar after trigger)
    # The loop above already attempts exit each bar once triggered because
    # bars_held keeps growing and close<entry_block_min persists typically;
    # but to guarantee a forced exit isn't lost when conditions turn false,
    # track a pending-exit flag explicitly.
    entries2 = pd.Series(False, index=df.index)
    exits2 = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0
    entry_block_min = np.nan
    pending_exit = False

    for i in range(n):
        if in_position:
            bars_held += 1
            if not pending_exit:
                if bars_held >= h or close.iloc[i] < entry_block_min:
                    pending_exit = True

            if pending_exit:
                if not is_midnight.iloc[i]:
                    exits2.iloc[i] = True
                    in_position = False
                    pending_exit = False
                    bars_held = 0
                    entry_block_min = np.nan
            continue

        if raw_signal.iloc[i] and not is_midnight.iloc[i]:
            entries2.iloc[i] = True
            in_position = True
            bars_held = 0
            entry_block_min = block_min.iloc[i]

    return entries2, exits2