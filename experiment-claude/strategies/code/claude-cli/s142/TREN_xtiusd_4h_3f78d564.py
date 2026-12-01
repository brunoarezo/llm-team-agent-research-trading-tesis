import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (5, 25, "int"),
    "n_slow": (20, 80, "int"),
    "slope_lag": (3, 20, "int"),
    "atr_mult": (1.5, 5.0, "float"),
}


def indicators(df, n_fast, n_slow, slope_lag, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ema_fast = close.ewm(span=n_fast, adjust=False, min_periods=n_fast).mean()
    ema_slow = close.ewm(span=n_slow, adjust=False, min_periods=n_slow).mean()

    slow_slope = ema_slow - ema_slow.shift(slope_lag)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()

    trail_stop = close.rolling(window=n_slow, min_periods=1).max() - atr_mult * atr

    out = pd.DataFrame(index=df.index)
    out["ema_fast"] = ema_fast
    out["ema_slow"] = ema_slow
    out["slow_slope"] = slow_slope
    out["atr"] = atr
    out["trail_stop"] = trail_stop
    return out


def generate_signals(df, n_fast, n_slow, slope_lag, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ema_fast = close.ewm(span=n_fast, adjust=False, min_periods=n_fast).mean()
    ema_slow = close.ewm(span=n_slow, adjust=False, min_periods=n_slow).mean()

    prev_fast = ema_fast.shift(1)
    prev_slow = ema_slow.shift(1)

    cross_up = (ema_fast > ema_slow) & (prev_fast <= prev_slow)
    cross_down = (ema_fast < ema_slow) & (prev_fast >= prev_slow)

    slow_slope = ema_slow - ema_slow.shift(slope_lag)
    slope_positive = slow_slope > 0

    entries = (cross_up & slope_positive).fillna(False)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    running_max = np.nan

    entries_arr = entries.to_numpy()
    cross_down_arr = cross_down.fillna(False).to_numpy()
    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    atr_arr = atr.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            if high_arr[i] > running_max:
                running_max = high_arr[i]

            atr_val = atr_arr[i]
            trail_level = running_max - atr_mult * atr_val if not np.isnan(atr_val) else np.nan

            hit_trail = (not np.isnan(trail_level)) and (close_arr[i] < trail_level)
            hit_cross = cross_down_arr[i]

            if hit_trail or hit_cross:
                exits_arr[i] = True
                in_position = False
                running_max = np.nan
        else:
            if entries_arr[i]:
                in_position = True
                running_max = high_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits