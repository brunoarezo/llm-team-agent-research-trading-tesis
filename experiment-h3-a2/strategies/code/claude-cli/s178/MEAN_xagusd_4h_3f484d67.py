import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_bajistas": (1, 6, "int"),
    "k_atr": (0.1, 2.0, "float"),
    "atr_n": (5, 30, "int"),
    "ratio_tics": (0.2, 1.5, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, n_bajistas, k_atr, atr_n, ratio_tics, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(atr_n, min_periods=atr_n).mean()

    is_bearish = (close < open_).astype(float)
    bearish_run_sum = is_bearish.rolling(n_bajistas, min_periods=n_bajistas).sum()

    price_change = close - close.shift(n_bajistas)

    vol_short = volume.rolling(n_bajistas, min_periods=n_bajistas).mean()
    vol_long = volume.rolling(atr_n, min_periods=atr_n).mean()
    vol_ratio = vol_short / vol_long

    entry_cond1 = bearish_run_sum >= n_bajistas
    entry_cond2 = price_change <= (-k_atr * atr)
    entry_cond3 = vol_ratio <= ratio_tics

    prior_bar_high = high.shift(1)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["bearish_run_sum"] = bearish_run_sum
    out["price_change"] = price_change
    out["vol_short"] = vol_short
    out["vol_long"] = vol_long
    out["vol_ratio"] = vol_ratio
    out["prior_bar_high"] = prior_bar_high
    out["entry_cond1"] = entry_cond1.astype(float)
    out["entry_cond2"] = entry_cond2.astype(float)
    out["entry_cond3"] = entry_cond3.astype(float)
    return out


def generate_signals(df, n_bajistas, k_atr, atr_n, ratio_tics, hold_max):
    ind = indicators(df, n_bajistas, k_atr, atr_n, ratio_tics, hold_max)

    entry_signal = (
        (ind["entry_cond1"] > 0.5)
        & (ind["entry_cond2"] > 0.5)
        & (ind["entry_cond3"] > 0.5)
    ).to_numpy(copy=True)

    close_arr = df["close"].to_numpy(copy=True)
    high_arr = df["high"].to_numpy(copy=True)

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    ref_high = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_arr[i] > ref_high or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                ref_high = np.nan
                bars_held = 0

        if (not in_position) and entry_signal[i] and i >= 1:
            entries_arr[i] = True
            in_position = True
            ref_high = high_arr[i - 1]
            bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits