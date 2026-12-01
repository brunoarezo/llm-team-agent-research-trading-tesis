import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "m": (6, 20, "int"),
    "p": (1, 4, "int"),
    "hold": (3, 10, "int"),
}

def indicators(df, m, p, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr_abs = tr.rolling(20, min_periods=20).mean()
    atr_pct = atr_abs / close

    H_raw = high.rolling(m, min_periods=m).max()
    H = H_raw.shift(p)

    atr_pct_shift = atr_pct.shift(p)

    band = 1.5 * atr_pct_shift * math.sqrt(p) * H

    shelf_high_max = high.rolling(p, min_periods=p).max().shift(1) if p > 1 else high.shift(1)
    shelf_low_min = low.rolling(p, min_periods=p).min().shift(1) if p > 1 else low.shift(1)

    threshold = H - band

    out = pd.DataFrame({
        "H": H,
        "threshold": threshold,
        "shelf_high_max": shelf_high_max,
        "shelf_low_min": shelf_low_min,
        "atr_pct": atr_pct,
        "close": close,
        "open": open_,
    }, index=df.index)

    return out


def generate_signals(df, m, p, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    idx = df.index

    ind = indicators(df, m, p, hold)
    H = ind["H"]
    threshold = ind["threshold"]
    shelf_high_max = ind["shelf_high_max"]
    shelf_low_min = ind["shelf_low_min"]

    cond1 = shelf_high_max < H
    cond2 = shelf_low_min > threshold
    cond3 = (close > H) & (close > open_)

    if isinstance(idx, pd.DatetimeIndex):
        hour = idx.hour
        is_midnight = pd.Series(hour == 0, index=idx)
        is_4am = pd.Series(hour == 4, index=idx)
    else:
        is_midnight = pd.Series(False, index=idx)
        is_4am = pd.Series(False, index=idx)

    cond4 = ~is_midnight

    raw_entry = cond1 & cond2 & cond3 & cond4
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    threshold_vals = threshold.values
    midnight_vals = is_midnight.values
    fouram_vals = is_4am.values
    entry_sig = raw_entry.values

    in_position = False
    entry_idx = -1
    hard_cap = 14

    for t in range(n):
        if in_position:
            bars_since = t - entry_idx
            exit_now = False

            if bars_since >= hold:
                exit_now = True
            if not exit_now and not np.isnan(threshold_vals[t]):
                if close_vals[t] < threshold_vals[t]:
                    exit_now = True
            if not exit_now and bars_since >= hard_cap:
                exit_now = True

            if exit_now:
                if midnight_vals[t]:
                    pass
                else:
                    exits[t] = True
                    in_position = False
                    entry_idx = -1
                    continue

            if bars_since >= hard_cap and midnight_vals[t]:
                exits[t] = True
                in_position = False
                entry_idx = -1
                continue

        if not in_position:
            if entry_sig[t]:
                entries[t] = True
                in_position = True
                entry_idx = t

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)

    return entries_s, exits_s