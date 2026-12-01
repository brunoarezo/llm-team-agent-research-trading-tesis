import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_manana": (0.2, 1.5, "float"),
    "clv_min": (0.4, 0.75, "float"),
    "hold": (2, 8, "int"),
}


def indicators(df, k_manana, clv_min, hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_close = np.log(close)
    r = log_close.diff()

    abs_r = r.abs()
    s = abs_r.rolling(window=30).mean().shift(1)

    rng = (high - low)
    clv = (close - low) / rng.replace(0.0, np.nan)
    clv = clv.fillna(0.0)

    hour = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["s"] = s
    out["clv"] = clv
    out["hour"] = hour
    out["threshold"] = k_manana * s
    out["r_over_threshold"] = r - k_manana * s
    return out


def generate_signals(df, k_manana, clv_min, hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    n = len(df)

    log_close = np.log(close)
    r = log_close.diff()
    abs_r = r.abs()
    s = abs_r.rolling(window=30).mean().shift(1)

    rng = (high - low)
    clv = (close - low) / rng.replace(0.0, np.nan)
    clv = clv.fillna(0.0)

    hour = pd.Series(df.index.hour, index=df.index)

    signal_bar = (
        (hour == 16)
        & (r >= k_manana * s)
        & (clv >= clv_min)
    ).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    low_vals = low.values
    signal_vals = signal_bar.values

    position_open = False
    entry_idx = None
    signal_low = None
    exit_deadline_idx = None
    waiting_exit = False

    i = 0
    while i < n:
        if not position_open:
            # Check for a signal bar at i-1 whose entry would be at i,
            # only if we are not already scheduled to enter here from
            # a previous loop pass (handled by single-pass forward scan).
            pass
        i += 1

    # Forward scan implementing: one position at a time, entry at open of bar
    # right after a signal bar, exit at open of bar right after the first
    # close-below-signal-low bar (after entry) or after `hold` bars.
    i = 0
    while i < n:
        if not position_open:
            if i >= 1 and signal_vals[i - 1]:
                # entry at open of bar i
                entries.iloc[i] = True
                position_open = True
                entry_idx = i
                signal_low = low_vals[i - 1]
                exit_deadline_idx = i + hold
                i += 1
                continue
            i += 1
        else:
            # position open; look for exit condition starting from entry_idx+1
            # We scan bar by bar; condition: close[j] < signal_low for some
            # bar j > entry_idx -> exit at open of bar j+1.
            # Also time exit at open of bar entry_idx+hold.
            if close_vals[i] < signal_low:
                exit_bar = i + 1
            elif i >= exit_deadline_idx:
                exit_bar = i + 1 if i == exit_deadline_idx else None
                if exit_bar is None:
                    exit_bar = exit_deadline_idx
            else:
                exit_bar = None

            if exit_bar is not None:
                # postpone if exit bar is hour 00:00
                eb = exit_bar
                while eb < n and df.index[eb].hour == 0:
                    eb += 1
                if eb < n:
                    exits.iloc[eb] = True
                position_open = False
                entry_idx = None
                signal_low = None
                exit_deadline_idx = None
            i += 1

    return entries, exits