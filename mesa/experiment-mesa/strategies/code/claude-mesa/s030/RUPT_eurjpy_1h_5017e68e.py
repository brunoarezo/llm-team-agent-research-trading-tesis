import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (12, 120, "int"),
    "m": (0.0, 0.6, "float"),
    "w_lo": (0.5, 4.0, "float"),
    "w_hi": (2.5, 7.0, "float"),
    "h": (2, 12, "int"),
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, n_atr, m, w_lo, w_hi, h):
    high = df["high"]
    low = df["low"]

    tr = _true_range(df)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    hour = df.index.hour
    day = pd.Series(df.index.date, index=df.index)

    asian_mask = (hour >= 1) & (hour <= 8)

    high_asian = high.where(asian_mask)
    low_asian = low.where(asian_mask)

    # Running max/min of the asian window, revealed causally bar by bar,
    # held constant (via ffill) once the asian window of that day has closed.
    asian_high = high_asian.groupby(day, group_keys=False).apply(
        lambda s: s.cummax().ffill()
    )
    asian_low = low_asian.groupby(day, group_keys=False).apply(
        lambda s: s.cummin().ffill()
    )

    asian_w = (asian_high - asian_low) / atr
    breakout_level = asian_high + m * atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "asian_high": asian_high,
            "asian_low": asian_low,
            "asian_w": asian_w,
            "breakout_level": breakout_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, m, w_lo, w_hi, h):
    ind = indicators(df, n_atr, m, w_lo, w_hi, h)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hour = df.index.hour.to_numpy()
    day = np.array(df.index.date)

    close = df["close"].to_numpy()
    asian_high = ind["asian_high"].to_numpy()
    asian_w = ind["asian_w"].to_numpy()
    atr = ind["atr"].to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    entry_day = None
    entered_today = None

    for i in range(n):
        h_ = hour[i]
        d = day[i]

        if in_position:
            bars_held += 1
            cap_reached = (h_ >= 18) or (d != entry_day)
            if bars_held >= h or cap_reached:
                exits_arr[i] = True
                in_position = False
            continue

        if 9 <= h_ <= 12 and d != entered_today:
            ah = asian_high[i]
            aw = asian_w[i]
            a = atr[i]
            if np.isfinite(ah) and np.isfinite(aw) and np.isfinite(a):
                if close[i] > ah + m * a and (w_lo <= aw <= w_hi):
                    entries_arr[i] = True
                    in_position = True
                    bars_held = 0
                    entry_day = d
                    entered_today = d

    entries[:] = entries_arr
    exits[:] = exits_arr
    return entries, exits