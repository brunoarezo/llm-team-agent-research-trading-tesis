import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "exp_mult": (1.1, 2.5, "float"),
    "upper_third": (0.20, 0.45, "float"),
    "hold_bars": (2, 10, "int"),
}


def indicators(df, atr_n, exp_mult, upper_third, hold_bars):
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

    atr = tr.rolling(atr_n).mean()
    atr_prev = atr.shift(1)

    bar_range = high - low
    range_ratio = bar_range / atr_prev

    close_to_close_ret = close.pct_change()

    close_position = (close - low) / bar_range.replace(0, np.nan)

    session_date = df.index.normalize()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["bar_range"] = bar_range
    out["range_ratio"] = range_ratio
    out["close_to_close_ret"] = close_to_close_ret
    out["close_position"] = close_position
    out["session_date"] = session_date
    return out


def generate_signals(df, atr_n, exp_mult, upper_third, hold_bars):
    ind = indicators(df, atr_n, exp_mult, upper_third, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    session_date = ind["session_date"]
    range_ratio = ind["range_ratio"]
    ret = ind["close_to_close_ret"]
    close_pos = ind["close_position"]
    high = df["high"]
    close = df["close"]

    signal_bar = (
        (range_ratio > exp_mult)
        & (ret < 0)
        & (close_pos > (1.0 - upper_third))
    ).fillna(False)

    for i in range(1, n - 1):
        if not signal_bar.iloc[i]:
            continue
        entry_idx = i + 1
        if session_date.iloc[entry_idx] != session_date.iloc[i]:
            continue

        entries.iloc[entry_idx] = True
        signal_high = high.iloc[i]

        entry_session = session_date.iloc[entry_idx]
        last_session_idx = entry_idx
        j = entry_idx
        while j < n and session_date.iloc[j] == entry_session:
            last_session_idx = j
            j += 1

        max_hold_idx = min(entry_idx + hold_bars, last_session_idx)

        exit_idx = None
        for k in range(entry_idx + 1, max_hold_idx + 1):
            if close.iloc[k] > signal_high:
                exit_idx = k
                break

        if exit_idx is None:
            exit_idx = max_hold_idx
            if exit_idx <= entry_idx:
                exit_idx = min(entry_idx + 1, last_session_idx)

        if exit_idx <= entry_idx:
            exit_idx = entry_idx

        exits.iloc[exit_idx] = True

    return entries, exits