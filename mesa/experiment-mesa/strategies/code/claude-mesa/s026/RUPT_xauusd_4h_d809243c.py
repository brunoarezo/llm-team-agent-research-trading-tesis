import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n": (12, 45, "int"),
    "pre_max": (0.0, 1.5, "float"),
    "buf": (0.1, 0.4, "float"),
    "hold": (2, 12, "int"),
}


def indicators(df, n, pre_max, buf, hold):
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
    atr = tr.rolling(14).mean()
    atr_prev = atr.shift(1)

    # level[t] = max(high[t-n .. t-1]) -> rolling max over n bars, shifted so
    # the current bar t never sees its own high.
    level = high.rolling(n).max().shift(1)

    pre = (close.shift(1) - close.shift(13)) / atr_prev
    threshold = level + buf * atr_prev

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr
    out["atr_prev"] = atr_prev
    out["level"] = level
    out["pre"] = pre
    out["threshold"] = threshold
    out["close"] = close
    return out


def generate_signals(df, n, pre_max, buf, hold):
    ind = indicators(df, n, pre_max, buf, hold)
    close = df["close"]
    level = ind["level"]
    threshold = ind["threshold"]
    pre = ind["pre"]

    breakout = close > threshold
    entry_cond = (breakout & (pre <= pre_max)).fillna(False)

    hours = df.index.hour
    allowed_hours = pd.Series(hours, index=df.index).isin([8, 12, 16])

    # The breakout is confirmed on closed bar t; the candidate execution bar
    # is t+1. If t+1 is not an allowed (London/NY) hour the signal is
    # discarded outright (not postponed).
    raw_entry_trigger = entry_cond.shift(1).fillna(False) & allowed_hours

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    close_vals = close.values
    level_vals = level.values
    hour_vals = hours.values
    trigger_vals = raw_entry_trigger.values

    in_position = False
    entry_pos = -1
    active_level = np.nan
    exit_due_idx = None

    for i in range(n_bars):
        if in_position:
            if exit_due_idx is None:
                bars_held = i - entry_pos
                fail = close_vals[i] < active_level
                max_hold = bars_held >= hold
                if fail or max_hold:
                    j = i + 1
                    if j < n_bars and hour_vals[j] == 0:
                        j += 1
                    exit_due_idx = j

            if exit_due_idx is not None and i == exit_due_idx and i < n_bars:
                exits[i] = True
                in_position = False
                exit_due_idx = None
                entry_pos = -1
                active_level = np.nan
        else:
            if trigger_vals[i]:
                entries[i] = True
                in_position = True
                entry_pos = i
                active_level = level_vals[i - 1] if i - 1 >= 0 else np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits