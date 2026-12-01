import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (5, 30, "int"),
    "n_slow": (40, 150, "int"),
    "slope_n": (5, 40, "int"),
    "atr_n": (7, 30, "int"),
    "k_atr": (1.5, 5.0, "float"),
}


def indicators(df, n_fast, n_slow, slope_n, atr_n, k_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_fast = close.rolling(n_fast).mean()
    ma_slow = close.rolling(n_slow).mean()
    ma_slow_prev = ma_slow.shift(slope_n)
    ma_slope = ma_slow - ma_slow_prev

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ma_fast"] = ma_fast
    out["ma_slow"] = ma_slow
    out["ma_slope"] = ma_slope
    out["atr"] = atr
    return out


def generate_signals(df, n_fast, n_slow, slope_n, atr_n, k_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, n_fast, n_slow, slope_n, atr_n, k_atr)
    ma_fast = ind["ma_fast"]
    ma_slow = ind["ma_slow"]
    ma_slope = ind["ma_slope"]
    atr = ind["atr"]

    prev_close = close.shift(1)
    prev_ma_fast = ma_fast.shift(1)

    cross_up = (prev_close <= prev_ma_fast) & (close > ma_fast)
    above_slow = close > ma_slow
    positive_slope = ma_slope > 0

    entries = cross_up & above_slow & positive_slope
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None
    running_max_close = -np.inf

    close_vals = close.values
    atr_vals = atr.values
    ma_slow_vals = ma_slow.values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            running_max_close = max(running_max_close, close_vals[i])
            trail_band = running_max_close - k_atr * atr_vals[i]

            exit_cond = False
            if not np.isnan(trail_band) and close_vals[i] < trail_band:
                exit_cond = True
            if not np.isnan(ma_slow_vals[i]) and close_vals[i] < ma_slow_vals[i]:
                exit_cond = True

            if exit_cond:
                exits_vals[i] = True
                in_position = False
                entry_idx = None
                running_max_close = -np.inf
                continue

        if not in_position and entries_vals[i]:
            in_position = True
            entry_idx = i
            running_max_close = close_vals[i]

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits