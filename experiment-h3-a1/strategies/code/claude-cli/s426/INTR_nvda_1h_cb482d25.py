import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_mult": (0.2, 1.5, "float"),
    "close_pos_min": (0.4, 0.8, "float"),
    "hold_bars": (1, 8, "int"),
    "atr_len": (5, 30, "int"),
}


def _session_day(index):
    return pd.Series(index.date, index=index)


def indicators(df, gap_mult, close_pos_min, hold_bars, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    day = _session_day(df.index)
    is_first_bar = day.ne(day.shift(1)).fillna(True)

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    # ATR value "as of" the previous session close (use ATR from the bar
    # right before the session's first bar, shifted forward so it's known
    # at the open of the first bar -- no lookahead).
    atr_prev = atr.shift(1)

    # Prior session close: close of the bar right before the first bar
    prior_session_close = close.shift(1)

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    gap_size = open_ - prior_session_close
    gap_threshold = gap_mult * atr_prev

    gap_up_confirmed = is_first_bar & (gap_size > gap_threshold) & \
        (close_pos >= close_pos_min) & (close > open_)

    out = pd.DataFrame({
        "is_first_bar": is_first_bar.astype(float),
        "atr": atr,
        "gap_size": gap_size,
        "gap_threshold": gap_threshold,
        "close_pos": close_pos,
        "gap_up_confirmed": gap_up_confirmed.astype(float),
        "day_code": pd.Series(pd.factorize(day)[0], index=df.index).astype(float),
    })
    return out


def generate_signals(df, gap_mult, close_pos_min, hold_bars, atr_len):
    ind = indicators(df, gap_mult, close_pos_min, hold_bars, atr_len)

    entries = ind["gap_up_confirmed"].astype(bool).copy()
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    day = _session_day(df.index)
    is_first_bar = ind["is_first_bar"].astype(bool)

    low = df["low"]
    close = df["close"]

    entry_positions = np.where(entries.values)[0]

    for pos in entry_positions:
        entry_day = day.iloc[pos]
        first_bar_low = low.iloc[pos]
        exit_pos = None

        # Scan forward from the bar after entry
        for offset in range(1, hold_bars + 1):
            idx = pos + offset
            if idx >= n:
                exit_pos = n - 1
                break
            # Stop if we've moved to a new session (must close before session end)
            if day.iloc[idx] != entry_day:
                exit_pos = idx - 1 if idx - 1 > pos else pos
                break
            # Invalidation: close below first bar's low
            if close.iloc[idx] < first_bar_low:
                exit_pos = idx
                break
            if offset == hold_bars:
                exit_pos = idx
                break

        if exit_pos is None:
            exit_pos = min(pos + hold_bars, n - 1)

        if exit_pos > pos:
            exits.iloc[exit_pos] = True
        else:
            # force exit on the very next bar if available
            if pos + 1 < n:
                exits.iloc[pos + 1] = True
            else:
                exits.iloc[pos] = True

    return entries, exits