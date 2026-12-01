import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w": (8, 40, "int"),
    "p": (3.0, 15.0, "float"),
    "hold_mult": (0.2, 1.5, "float"),
}


def _max_drawdown_pct(arr):
    # arr: 1D array of closes within the rolling window, chronological order.
    # Peak-to-valley drawdown measured against the RUNNING max up to each
    # point inside the window (not the window's global max), so a window
    # that dips and then recovers to a new high still registers the dip.
    if np.any(np.isnan(arr)):
        return np.nan
    running_max = np.maximum.accumulate(arr)
    dd = (running_max - arr) / running_max
    return dd.max()


def indicators(df, w, p, hold_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=100, min_periods=100).mean()
    atrp = atr / close

    window_max_close = close.rolling(window=w, min_periods=w).max()
    is_top = (close == window_max_close)

    max_drawdown = close.rolling(window=w, min_periods=w).apply(
        _max_drawdown_pct, raw=True
    )

    threshold = p * atrp * math.sqrt(w / 24.0)

    hold = max(8, min(round(hold_mult * w), 36))

    out = pd.DataFrame(index=df.index)
    out["atrp"] = atrp
    out["window_max_close"] = window_max_close
    out["is_top"] = is_top.astype(float)
    out["max_drawdown"] = max_drawdown
    out["threshold"] = threshold
    out["hold"] = float(hold)
    return out


def generate_signals(df, w, p, hold_mult):
    close = df["close"]
    n = len(df)

    ind = indicators(df, w, p, hold_mult)
    is_top = ind["is_top"].fillna(0).astype(bool).to_numpy()
    max_dd = ind["max_drawdown"].to_numpy()
    threshold = ind["threshold"].to_numpy()
    dd_cond = np.where(np.isnan(max_dd), False, max_dd >= threshold)

    hold = max(8, min(round(hold_mult * w), 36))

    hours = df.index.hour
    tradable_hours = {4, 8, 12, 16, 20}

    close_vals = close.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    pending_exit = False

    for i in range(n):
        hour = hours[i]

        if in_position:
            if pending_exit:
                # Exit was due on a non-tradable (00:00) bar and got
                # postponed; execute it now at this bar's close.
                exits[i] = True
                in_position = False
                pending_exit = False
                entry_i = -1
                continue

            bars_held = i - entry_i
            hold_reached = bars_held >= hold

            below_min3 = False
            if i >= 3:
                below_min3 = close_vals[i] < close_vals[i - 3:i].min()

            if hold_reached or below_min3:
                if hour == 0:
                    pending_exit = True
                else:
                    exits[i] = True
                    in_position = False
                    entry_i = -1
        else:
            if hour in tradable_hours:
                if is_top[i] and dd_cond[i]:
                    entries[i] = True
                    in_position = True
                    entry_i = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits