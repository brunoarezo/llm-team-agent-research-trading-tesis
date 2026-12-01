import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_sigma": (0.5, 3.0, "float"),
    "n_vol": (10, 60, "int"),
    "lower_third": (0.15, 0.45, "float"),
    "hold_max": (1, 5, "int"),
}


def indicators(df, k_sigma, n_vol, lower_third, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    bar_return = close.pct_change()
    vol_std = bar_return.rolling(n_vol, min_periods=n_vol).std()

    rng = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / rng

    tick_vol = volume
    tick_vol_prev = volume.shift(1)
    tick_exhaustion = tick_vol - tick_vol_prev

    threshold = k_sigma * vol_std

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["vol_std"] = vol_std
    out["threshold"] = threshold
    out["close_pos_in_range"] = close_pos_in_range
    out["tick_vol"] = tick_vol
    out["tick_vol_prev"] = tick_vol_prev
    out["tick_exhaustion"] = tick_exhaustion
    out["lower_third_level"] = lower_third

    return out


def generate_signals(df, k_sigma, n_vol, lower_third, hold_max):
    ind = indicators(df, k_sigma, n_vol, lower_third, hold_max)

    close = df["close"]
    high = df["high"]

    cond_magnitude = ind["bar_return"] < -ind["threshold"]
    cond_lower_third = ind["close_pos_in_range"] <= lower_third
    cond_exhaustion = ind["tick_exhaustion"] < 0

    raw_entry = cond_magnitude & cond_lower_third & cond_exhaustion
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    in_position = False
    entry_idx = -1
    entry_high = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_entry_high = high.iloc[i] > entry_high
            forced = bars_held >= hold_max
            is_next_bar = i == entry_idx + 1

            if is_next_bar or hit_entry_high or forced:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                bars_held = 0
                continue

        if not in_position and raw_entry.iloc[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_high = high.iloc[i]
            bars_held = 0

    return entries, exits