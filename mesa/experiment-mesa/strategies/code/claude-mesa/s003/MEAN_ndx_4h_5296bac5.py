import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rng": (5, 35, "int"),
    "rec": (0.3, 2.0, "float"),
    "inval": (0.2, 1.5, "float"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, n_rng, rec, inval, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    prev_max_rng = rng.shift(1).rolling(window=n_rng, min_periods=n_rng).max()
    is_record_rng = rng > prev_max_rng

    pos_in_range = pd.Series(np.nan, index=df.index, dtype=float)
    valid = rng > 0
    pos_in_range[valid] = (close[valid] - low[valid]) / rng[valid]
    pos_in_range[~valid] = 1.0

    lower_third = pos_in_range <= 0.33

    is_midnight = df.index.hour == 0

    climax_signal = is_record_rng & lower_third

    out = pd.DataFrame(index=df.index)
    out["rng"] = rng
    out["prev_max_rng"] = prev_max_rng
    out["is_record_rng"] = is_record_rng.astype(float)
    out["pos_in_range"] = pos_in_range
    out["lower_third"] = lower_third.astype(float)
    out["climax_signal"] = climax_signal.astype(float)
    out["is_midnight"] = is_midnight.astype(float)
    out["anchor_low"] = low
    out["anchor_rng"] = rng
    return out


def generate_signals(df, n_rng, rec, inval, hold_max):
    ind = indicators(df, n_rng, rec, inval, hold_max)
    close = df["close"]
    n = len(df)

    climax_signal = ind["climax_signal"].to_numpy().astype(bool)
    is_midnight = ind["is_midnight"].to_numpy().astype(bool)
    anchor_low = ind["anchor_low"].to_numpy()
    anchor_rng = ind["anchor_rng"].to_numpy()
    close_vals = close.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    A = np.nan
    G = np.nan

    # Pending signal waiting to be executed on the next bar's close
    # because the triggering bar t was a midnight bar.
    pending_entry = False
    pending_A = np.nan
    pending_G = np.nan

    for t in range(n):
        # First, handle execution of a pending entry deferred from a
        # midnight bar (executed at close of the bar following it).
        if pending_entry and not in_position:
            in_position = True
            entry_idx = t
            A = pending_A
            G = pending_G
            entries[t] = True
            pending_entry = False
            pending_A = np.nan
            pending_G = np.nan
            # Cannot also exit on the same bar we just entered within
            # this loop iteration's signal; continue to next bar for exit checks.
            continue

        if in_position:
            bars_held = t - entry_idx
            price = close_vals[t]
            invalidation = price <= (A - inval * G)
            target = price >= (A + rec * G)
            timed_out = bars_held >= hold_max

            trigger_exit = invalidation or target or timed_out

            if trigger_exit:
                if is_midnight[t]:
                    # Defer the exit execution to the next bar's close.
                    # We mark a flag to force-exit at the next bar regardless
                    # of conditions there (level computations stay frozen).
                    pending_exit_force = True
                else:
                    exits[t] = True
                    in_position = False
                    entry_idx = -1
                    A = np.nan
                    G = np.nan
                    pending_exit_force = False
            else:
                pending_exit_force = False

            # Handle deferred forced exit at the very next bar.
            if pending_exit_force:
                # Look ahead is not allowed; instead, implement via state flag.
                force_exit_next = True
            else:
                force_exit_next = False

        # Check for new climax signal on this bar (only if flat and not
        # already holding a pending entry).
        if (not in_position) and (not pending_entry) and climax_signal[t]:
            if is_midnight[t]:
                pending_entry = True
                pending_A = anchor_low[t]
                pending_G = anchor_rng[t]
            else:
                in_position = True
                entry_idx = t
                A = anchor_low[t]
                G = anchor_rng[t]
                entries[t] = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s