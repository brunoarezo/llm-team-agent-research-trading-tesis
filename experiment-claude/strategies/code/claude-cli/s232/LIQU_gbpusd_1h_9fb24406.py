import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sigma_n": (10, 60, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "tick_mult": (1.2, 3.5, "float"),
    "max_hold": (2, 20, "int"),
    "stop_atr": (0.5, 3.5, "float"),
}


def indicators(df, sigma_n, k_sigma, tick_mult, max_hold, stop_atr):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_return = close / open_ - 1.0

    ret_std = bar_return.rolling(sigma_n, min_periods=sigma_n).std()
    tick_avg = volume.rolling(sigma_n, min_periods=sigma_n).mean()

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    displacement_sigma = bar_return.abs() / ret_std.replace(0.0, np.nan)
    tick_ratio = volume / tick_avg.replace(0.0, np.nan)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    bar_midpoint = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["ret_std"] = ret_std
    out["tick_avg"] = tick_avg
    out["close_pos_in_range"] = close_pos_in_range
    out["displacement_sigma"] = displacement_sigma
    out["tick_ratio"] = tick_ratio
    out["atr20"] = atr20
    out["bar_midpoint"] = bar_midpoint

    return out


def generate_signals(df, sigma_n, k_sigma, tick_mult, max_hold, stop_atr):
    ind = indicators(df, sigma_n, k_sigma, tick_mult, max_hold, stop_atr)
    close = df["close"]

    negative_return = ind["bar_return"] < 0.0
    large_displacement = ind["displacement_sigma"] > k_sigma
    tick_spike = ind["tick_ratio"] > tick_mult
    lower_third_close = ind["close_pos_in_range"] < (1.0 / 3.0)

    valid = ind["ret_std"].notna() & ind["tick_avg"].notna() & ind["atr20"].notna()

    entries = (
        negative_return
        & large_displacement
        & tick_spike
        & lower_third_close
        & valid
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    midpoint_vals = ind["bar_midpoint"].to_numpy()
    atr_vals = ind["atr20"].to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        entry_target = midpoint_vals[i]
        stop_level = entry_price - stop_atr * atr_vals[i]

        last = min(i + max_hold, n - 1)
        exit_pos = last  # default: time-based exit at max_hold barras después

        for j in range(i + 1, last + 1):
            cj = close_vals[j]
            if cj >= entry_target or cj <= stop_level:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits