import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (4, 6, "int"),
    "a_frac": (0.5, 0.9, "float"),
    "hold_max": (20, 36, "int"),
    "collapse_drop": (1, 4, "int"),
}


def _horizons(k):
    return [6 * (2 ** (j - 1)) for j in range(1, k + 1)]


def indicators(df, k, a_frac, hold_max, collapse_drop):
    close = df["close"]
    horizons = _horizons(k)

    agreement = pd.Series(0, index=df.index, dtype=float)
    for h in horizons:
        past = close.shift(h)
        agree_h = (close > past).astype(float)
        agree_h = agree_h.where(past.notna(), np.nan)
        agreement = agreement.add(agree_h, fill_value=0)

    # mark rows where not enough history exists for all horizons as NaN
    max_h = max(horizons)
    valid = close.shift(max_h).notna()
    agreement = agreement.where(valid, np.nan)

    a_min = math.ceil(a_frac * k)

    min_prev3 = pd.concat(
        [agreement.shift(1), agreement.shift(2), agreement.shift(3)], axis=1
    ).min(axis=1)

    out = pd.DataFrame(index=df.index)
    out["agreement"] = agreement
    out["a_min"] = a_min
    out["min_prev3"] = min_prev3
    return out


def generate_signals(df, k, a_frac, hold_max, collapse_drop):
    ind = indicators(df, k, a_frac, hold_max, collapse_drop)
    agreement = ind["agreement"]
    a_min = ind["a_min"].iloc[0] if len(ind) > 0 else math.ceil(a_frac * k)
    min_prev3 = ind["min_prev3"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_midnight = df.index.hour == 0 if hasattr(df.index, "hour") else pd.Series(False, index=df.index)

    agreement_vals = agreement.values
    min_prev3_vals = min_prev3.values
    midnight_vals = np.asarray(is_midnight)

    in_position = False
    bars_held = 0
    pending_entry_until = -1  # index deadline for pending entry execution
    pending_entry_bar = -1
    pending_exit_bar = -1  # whether an exit is pending to be executed

    for t in range(n):
        a_t = agreement_vals[t]
        a_prev = agreement_vals[t - 1] if t - 1 >= 0 else np.nan
        mp3 = min_prev3_vals[t]

        # --- handle pending entry execution (from a prior signal) ---
        if pending_entry_bar != -1:
            exec_idx = t
            if exec_idx > pending_entry_bar:
                if midnight_vals[exec_idx]:
                    if exec_idx - pending_entry_bar >= 2:
                        # expired, cannot execute, drop it
                        pending_entry_bar = -1
                    # else wait one more bar
                else:
                    if not in_position:
                        entries.iloc[exec_idx] = True
                        in_position = True
                        bars_held = 0
                    pending_entry_bar = -1

        # --- handle pending exit execution ---
        if pending_exit_bar != -1:
            exec_idx = t
            if exec_idx > pending_exit_bar:
                if midnight_vals[exec_idx]:
                    pass  # wait, hold counter keeps running (handled below)
                else:
                    if in_position:
                        exits.iloc[exec_idx] = True
                        in_position = False
                        bars_held = 0
                    pending_exit_bar = -1

        # --- update holding bar counter if in position ---
        if in_position and pending_exit_bar == -1:
            bars_held += 1

        # --- detect new entry signal at bar t (only if flat, no pending entry) ---
        if (
            not in_position
            and pending_entry_bar == -1
            and not np.isnan(a_t)
            and not np.isnan(a_prev)
            and not np.isnan(mp3)
        ):
            if a_t >= a_min and a_prev < a_min and mp3 <= (a_min - collapse_drop):
                pending_entry_bar = t

        # --- detect new exit signal at bar t (only if in position, no pending exit) ---
        if in_position and pending_exit_bar == -1:
            collapsed = (not np.isnan(a_t)) and (a_t <= (a_min - collapse_drop))
            timed_out = bars_held >= hold_max
            if collapsed or timed_out:
                pending_exit_bar = t

    return entries, exits