import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (8, 20, "int"),
    "p_min": (0.20, 0.80, "float"),
    "target_mult": (0.30, 1.00, "float"),
    "stop_mult": (0.70, 1.50, "float"),
    "hold_max": (6, 20, "int"),
}


def indicators(df, n, p_min, target_mult, stop_mult, hold_max):
    low = df["low"]
    high = df["high"]
    close = df["close"]

    lmin = low.shift(1).rolling(window=n, min_periods=n).min()
    rmed = (high - low).shift(1).rolling(window=n, min_periods=n).mean()

    perforacion = lmin - low
    perf_norm = perforacion / rmed.replace(0.0, np.nan)

    signal_raw = (low <= (lmin - p_min * rmed)) & (close > lmin) & rmed.notna() & (rmed > 0)

    target_level = close + target_mult * rmed
    stop_level = low - stop_mult * rmed

    out = pd.DataFrame(index=df.index)
    out["lmin"] = lmin
    out["rmed"] = rmed
    out["perforacion"] = perforacion
    out["perf_norm"] = perf_norm
    out["signal_raw"] = signal_raw.astype(float)
    out["target_level"] = target_level
    out["stop_level"] = stop_level
    return out


def generate_signals(df, n, p_min, target_mult, stop_mult, hold_max):
    ind = indicators(df, n, p_min, target_mult, stop_mult, hold_max)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    open_ = df["open"].values
    close_ = df["close"].values
    low_ = df["low"].values

    signal_raw = ind["signal_raw"].values
    rmed_vals = ind["rmed"].values
    lmin_vals = ind["lmin"].values

    in_position = False
    pos_entry_idx = -1
    pos_target = np.nan
    pos_stop = np.nan
    bars_in_pos = 0

    pending_signal_idx = -1  # index t of a confirmed signal awaiting entry execution
    pending_exit_at = -1     # index of bar where exit condition fired, waiting execution

    i = 0
    while i < n_bars:
        # Handle execution of a pending exit at the opening of this bar (first operable bar after trigger)
        if in_position and pending_exit_at != -1 and i > pending_exit_at:
            exits.iloc[i] = True
            in_position = False
            pending_exit_at = -1
            pos_entry_idx = -1
            bars_in_pos = 0

        # Handle execution of a pending entry at the opening of this bar
        if (not in_position) and pending_signal_idx != -1 and i > pending_signal_idx:
            entry_price = open_[i]
            t_sig = pending_signal_idx
            rmed_t = rmed_vals[t_sig]
            low_t = low_[t_sig]
            if not np.isnan(rmed_t) and rmed_t > 0:
                target_price = entry_price + target_mult * rmed_t
                stop_price = low_t - stop_mult * rmed_t

                # cancellation clause: if opening already satisfies exit condition, cancel
                if (entry_price >= target_price) or (entry_price <= stop_price):
                    pending_signal_idx = -1
                else:
                    entries.iloc[i] = True
                    in_position = True
                    pos_entry_idx = i
                    pos_target = target_price
                    pos_stop = stop_price
                    bars_in_pos = 0
                    pending_signal_idx = -1
            else:
                pending_signal_idx = -1

        # Evaluate exit conditions on current bar if in position (after possible entry this bar)
        if in_position and pending_exit_at == -1:
            # only evaluate exit on bars at or after entry bar
            if i >= pos_entry_idx:
                bars_since_entry = i - pos_entry_idx
                triggered = False
                if close_[i] >= pos_target:
                    triggered = True
                elif close_[i] <= pos_stop:
                    triggered = True
                elif bars_since_entry >= hold_max:
                    triggered = True
                if triggered:
                    pending_exit_at = i

        # Evaluate new signal on current bar (only if no position open and no pending signal)
        if (not in_position) and pending_signal_idx == -1 and i >= n:
            if signal_raw[i] == 1.0:
                pending_signal_idx = i

        i += 1

    return entries, exits