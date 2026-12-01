import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "j": (2, 20, "int"),
    "p": (0.15, 0.75, "float"),
    "hold": (15, 70, "int"),
}

BROKER_OFFSET = 7  # broker hour = NY hour + 7
PREMARKET_BROKER_HOUR = 15
REF_WINDOW = 500
ATR_WINDOW = 50


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def _compute_on_filtered(df, j):
    # Filter out premarket broker-hour-15 bars for indicator computation.
    broker_hour = df.index.hour
    mask = broker_hour != PREMARKET_BROKER_HOUR
    sub = df.loc[mask].copy()

    tr = _true_range(sub)
    atr50 = tr.rolling(ATR_WINDOW, min_periods=ATR_WINDOW).mean()

    close = sub["close"]
    close_shift_j = close.shift(j)
    close_shift_2j = close.shift(2 * j)

    accel_raw = (close - close_shift_j) - (close_shift_j - close_shift_2j)
    denom = atr50 * math.sqrt(j)
    a = accel_raw / denom.replace(0.0, np.nan)

    # Percentile rank of a_t within the previous REF_WINDOW closed bars (excluding current)
    def rolling_pct_rank(series, window):
        arr = series.to_numpy()
        n = len(arr)
        out = np.full(n, np.nan)
        for i in range(window, n):
            hist = arr[i - window:i]
            if np.isnan(arr[i]) or np.isnan(hist).all():
                continue
            valid = hist[~np.isnan(hist)]
            if len(valid) == 0:
                continue
            out[i] = np.mean(valid < arr[i])
        return pd.Series(out, index=series.index)

    pct_rank = rolling_pct_rank(a, REF_WINDOW)

    rise_cond = close > close_shift_2j

    result = pd.DataFrame({
        "a": a,
        "pct_rank": pct_rank,
        "rise_cond": rise_cond,
        "atr50": atr50,
    }, index=sub.index)

    return result


def indicators(df, j, p, hold):
    filtered = _compute_on_filtered(df, j)
    # Reindex back onto the full df index; premarket bars get NaN (not operable anyway)
    out = filtered.reindex(df.index)
    out["broker_hour"] = df.index.hour
    return out


def generate_signals(df, j, p, hold):
    j = int(j)
    hold = int(hold)
    ind = indicators(df, j, p, hold)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    broker_hour = df.index.hour.to_numpy()
    a_vals = ind["a"].to_numpy()
    pct_vals = ind["pct_rank"].to_numpy()
    rise_vals = ind["rise_cond"].to_numpy()

    # raw signal condition (on bars where indicator is defined)
    raw_signal = np.zeros(n, dtype=bool)
    for i in range(n):
        if np.isnan(pct_vals[i]) or np.isnan(a_vals[i]):
            continue
        if bool(rise_vals[i]) and pct_vals[i] >= (1.0 - p):
            raw_signal[i] = True

    in_position = False
    entry_idx = -1
    exit_due_idx = None  # pending exit bar index (time-based), may be postponed

    i = 0
    pending_entry_check_idx = None  # index to re-check signal if entry postponed from bar15->bar16

    while i < n:
        if not in_position:
            # Determine if a signal at bar i triggers an entry (possibly postponed)
            fire_entry = False

            if pending_entry_check_idx == i:
                # This is the postponed re-check bar (broker hour 16 following a signal at 15)
                if broker_hour[i] != PREMARKET_BROKER_HOUR and raw_signal[i]:
                    fire_entry = True
                pending_entry_check_idx = None
            elif raw_signal[i]:
                if broker_hour[i] == PREMARKET_BROKER_HOUR:
                    # postpone to next bar (broker hour 16), discard if not valid there
                    if i + 1 < n:
                        pending_entry_check_idx = i + 1
                    fire_entry = False
                else:
                    fire_entry = True

            if fire_entry:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                exit_due_idx = i + hold

        else:
            if exit_due_idx is not None and i == exit_due_idx:
                if broker_hour[i] == PREMARKET_BROKER_HOUR:
                    # postpone exit to next bar
                    exit_due_idx = i + 1
                else:
                    exits.iloc[i] = True
                    in_position = False
                    exit_due_idx = None
            elif exit_due_idx is not None and i > exit_due_idx:
                # safety: if we somehow passed it (shouldn't happen), force exit now
                exits.iloc[i] = True
                in_position = False
                exit_due_idx = None

        i += 1

    # If position remains open at the end without a valid exit bar, force exit on last bar
    if in_position:
        exits.iloc[-1] = True

    return entries, exits