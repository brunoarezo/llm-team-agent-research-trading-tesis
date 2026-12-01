import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_range": (10, 24, "int"),
    "hold_frac": (1.0, 2.0, "float"),
    "giveback_frac": (0.3, 0.7, "float"),
}


def indicators(df, n_range, hold_frac, giveback_frac):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_max_close = close.shift(1).rolling(window=n_range, min_periods=n_range).max()
    channel_high = high.rolling(window=n_range + 1, min_periods=n_range + 1).max()
    channel_low = low.rolling(window=n_range + 1, min_periods=n_range + 1).min()
    channel_range = channel_high - channel_low
    invalidation_level = prev_max_close - 0.25 * channel_range

    hold_bars = min(40, max(4, round(hold_frac * n_range)))

    out = pd.DataFrame(index=df.index)
    out["prev_max_close"] = prev_max_close
    out["channel_range"] = channel_range
    out["invalidation_level"] = invalidation_level
    out["breakout"] = (close > prev_max_close).astype(float)
    out["hold_bars"] = float(hold_bars)
    return out


def generate_signals(df, n_range, hold_frac, giveback_frac):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    n = len(df)

    prev_max_close = close.shift(1).rolling(window=n_range, min_periods=n_range).max()
    channel_high = high.rolling(window=n_range + 1, min_periods=n_range + 1).max()
    channel_low = low.rolling(window=n_range + 1, min_periods=n_range + 1).min()
    channel_range = channel_high - channel_low

    hold_bars = min(40, max(4, round(hold_frac * n_range)))

    close_vals = close.values
    prev_max_vals = prev_max_close.values
    range_vals = channel_range.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    S = np.nan
    peak_close = np.nan
    entry_price = np.nan

    for t in range(n):
        if not in_position:
            if (
                not np.isnan(prev_max_vals[t])
                and not np.isnan(range_vals[t])
                and close_vals[t] > prev_max_vals[t]
            ):
                entries[t] = True
                in_position = True
                entry_idx = t
                entry_price = close_vals[t]
                L = prev_max_vals[t]
                R = range_vals[t]
                S = L - 0.25 * R
                peak_close = entry_price
        else:
            u = t
            if u <= entry_idx:
                continue
            c = close_vals[u]
            if c > peak_close:
                peak_close = c

            invalidated = c < S
            giveback_triggered = False
            if peak_close > entry_price:
                threshold = peak_close - giveback_frac * (peak_close - entry_price)
                if c <= threshold:
                    giveback_triggered = True
            time_exit = (u - entry_idx) >= hold_bars

            if invalidated or giveback_triggered or time_exit:
                exits[u] = True
                in_position = False
                entry_idx = -1
                S = np.nan
                peak_close = np.nan
                entry_price = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s