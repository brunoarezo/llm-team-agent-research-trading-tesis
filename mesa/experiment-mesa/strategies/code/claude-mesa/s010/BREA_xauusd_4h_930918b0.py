import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (8, 20, "int"),
    "L": (3, 14, "int"),
    "hold_max": (16, 36, "int"),
}


def indicators(df, N, L, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    up_move = (close - close.shift(1)).clip(lower=0.0)
    rng = (high - low)

    up_sum = up_move.rolling(window=N, min_periods=N).sum()
    rng_sum = rng.rolling(window=N, min_periods=N).sum()

    U = up_sum / rng_sum.replace(0.0, np.nan)
    U = U.clip(lower=0.0, upper=1.0)

    # trailing max of U over the previous L bars (excluding current bar)
    U_prev = U.shift(1)
    U_trail_max = U_prev.rolling(window=L, min_periods=L).max()

    # trailing max of close over the previous N bars (excluding current bar)
    close_prev = close.shift(1)
    close_trail_max = close_prev.rolling(window=N, min_periods=N).max()

    # trailing min of low over the 8 bars before t (fixed constant per spec)
    low_trail_min_8 = low.shift(1).rolling(window=8, min_periods=8).min()

    out = pd.DataFrame(index=df.index)
    out["U"] = U
    out["U_trail_max_L"] = U_trail_max
    out["close_trail_max_N"] = close_trail_max
    out["low_trail_min_8"] = low_trail_min_8
    out["record_cond"] = U > (1.05 * U_trail_max)
    out["no_new_high_cond"] = close < close_trail_max

    return out


def generate_signals(df, N, L, hold_max):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, N, L, hold_max)
    record_cond = ind["record_cond"]
    no_new_high_cond = ind["no_new_high_cond"]
    low_trail_min_8 = ind["low_trail_min_8"]

    raw_signal = (record_cond & no_new_high_cond).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    idx = df.index
    # Identify midnight bars (00:00) if the index has time information.
    try:
        hours = idx.hour
        is_midnight = (hours == 0)
    except AttributeError:
        is_midnight = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    pending_signal_bar = -1  # bar index where signal fired, waiting to execute

    i = 0
    while i < n:
        # Handle pending entry execution (midnight rule: wait up to 1 extra bar)
        if pending_signal_bar != -1 and not in_position:
            bars_since_signal = i - pending_signal_bar
            if bars_since_signal >= 1:
                if not (is_midnight[i] if isinstance(is_midnight, np.ndarray) else is_midnight.iloc[i]):
                    entries.iloc[i] = True
                    in_position = True
                    entry_bar = i
                    pending_signal_bar = -1
                elif bars_since_signal >= 2:
                    # expired, could not execute within two bars
                    pending_signal_bar = -1

        # Check for new signal (only if flat and no pending signal)
        if not in_position and pending_signal_bar == -1 and i < n:
            if bool(raw_signal.iloc[i]):
                pending_signal_bar = i

        # Check exit conditions if in position
        if in_position:
            bars_held = i - entry_bar
            time_exit = bars_held >= hold_max
            stop_exit = False
            if not np.isnan(low_trail_min_8.iloc[i]):
                stop_exit = close.iloc[i] < low_trail_min_8.iloc[i]

            if (time_exit or stop_exit):
                # schedule exit execution on next bar (with midnight postponement)
                exit_signal_bar = i
                j = i + 1
                while j < n:
                    if is_midnight[j] if isinstance(is_midnight, np.ndarray) else is_midnight.iloc[j]:
                        j += 1
                        continue
                    else:
                        exits.iloc[j] = True
                        break
                in_position = False
                entry_bar = -1
                # advance i to j so we don't re-trigger exit logic redundantly
                i = max(i, j)
                continue

        i += 1

    return entries, exits