import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (12, 48, "int"),
    "L": (8, 24, "int"),
    "hold_max": (20, 36, "int"),
}


def indicators(df, N, L, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    up_move = (close - close.shift(1)).clip(lower=0)
    rng = (high - low)

    sum_up = up_move.rolling(window=N, min_periods=N).sum()
    sum_rng = rng.rolling(window=N, min_periods=N).sum()

    U = sum_up / sum_rng.replace(0, np.nan)

    # trailing max of U over the L bars BEFORE current bar (excludes current)
    U_prev = U.shift(1)
    U_trailing_max = U_prev.rolling(window=L, min_periods=L).max()

    # rolling max close over the N bars BEFORE current bar (excludes current)
    close_prev = close.shift(1)
    close_window_max = close_prev.rolling(window=N, min_periods=N).max()

    # rolling min of lows over 8 bars before current bar (excludes current), for exit
    low_prev = low.shift(1)
    low_min_8 = low_prev.rolling(window=8, min_periods=8).min()

    out = pd.DataFrame(index=df.index)
    out["U"] = U
    out["U_trailing_max"] = U_trailing_max
    out["close_window_max"] = close_window_max
    out["low_min_8"] = low_min_8
    return out


def generate_signals(df, N, L, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, N, L, hold_max)
    U = ind["U"]
    U_trailing_max = ind["U_trailing_max"]
    close_window_max = ind["close_window_max"]
    low_min_8 = ind["low_min_8"]

    # Raw signal condition at close of bar t
    record_breakup = U > 1.05 * U_trailing_max
    not_new_close_max = close < close_window_max
    raw_signal = record_breakup & not_new_close_max & U.notna() & U_trailing_max.notna() & close_window_max.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_bar = -1
    pending_signal_bar = -1  # bar index where raw_signal fired, waiting to execute
    pending_exit = False  # pending exit waiting to execute (midnight rule)
    pending_exit_low_ref = np.nan

    # Determine "operable" bars: assume bar at 00:00 (hour==0) is not operable (per idea's midnight rule).
    # If index has no datetime/hour info, treat all bars as operable.
    try:
        hours = df.index.hour
        has_hour = True
    except AttributeError:
        has_hour = False

    def is_operable(idx):
        if not has_hour:
            return True
        return hours[idx] != 0

    i = 0
    while i < n:
        # Handle pending exit execution first
        if pending_exit:
            if is_operable(i):
                exits.iloc[i] = True
                in_position = False
                pending_exit = False
                entry_bar = -1
            # else wait for next operable bar
            i += 1
            continue

        # Handle pending entry execution
        if pending_signal_bar >= 0:
            age = i - pending_signal_bar
            if age >= 1 and age <= 2 and not in_position:
                if is_operable(i):
                    entries.iloc[i] = True
                    in_position = True
                    entry_bar = i
                    pending_signal_bar = -1
                    i += 1
                    continue
                else:
                    # not operable, wait one more bar if within budget
                    if age >= 2:
                        pending_signal_bar = -1
                    i += 1
                    continue
            else:
                # expired or already in position
                pending_signal_bar = -1

        # Check for new raw signal only if flat and not already pending
        if not in_position and pending_signal_bar < 0:
            if raw_signal.iloc[i]:
                pending_signal_bar = i

        # Check exit condition if in position
        if in_position:
            bars_held = i - entry_bar
            stop_level = low_min_8.iloc[i]
            hit_time_stop = bars_held >= hold_max
            hit_price_stop = (not np.isnan(stop_level)) and (close.iloc[i] < stop_level)
            if hit_time_stop or hit_price_stop:
                # schedule exit at next bar's open, respecting midnight rule
                if i + 1 < n:
                    if is_operable(i + 1):
                        exits.iloc[i + 1] = True
                        in_position = False
                        entry_bar = -1
                    else:
                        pending_exit = True

        i += 1

    return entries, exits