import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_win": (5, 30, "int"),
    "vol_mult": (1.2, 2.5, "float"),
    "recovery_frac": (0.2, 0.5, "float"),
    "exit_mult": (0.8, 1.2, "float"),
}


def indicators(df, vol_win, vol_mult, recovery_frac, exit_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low
    sma_rng = rng.rolling(vol_win).mean()

    rng_prev = rng.shift(1)
    sma_rng_prev = sma_rng.shift(1)
    close_prev = close.shift(1)
    high_prev = high.shift(1)
    low_prev = low.shift(1)

    extreme_range_prev = rng_prev > (vol_mult * sma_rng_prev)

    recovered_close_prev = close_prev > (high_prev - recovery_frac * rng_prev)

    rolling_min_low_prev = low.rolling(vol_win).min().shift(1)
    is_lowest_low_prev = low_prev <= rolling_min_low_prev

    exit_threshold = exit_mult * sma_rng

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["sma_range"] = sma_rng
    out["range_prev"] = rng_prev
    out["sma_range_prev"] = sma_rng_prev
    out["extreme_range_prev"] = extreme_range_prev
    out["close_prev"] = close_prev
    out["recovered_close_prev"] = recovered_close_prev
    out["rolling_min_low_prev"] = rolling_min_low_prev
    out["is_lowest_low_prev"] = is_lowest_low_prev
    out["exit_threshold"] = exit_threshold
    out["low_prev"] = low_prev

    return out


def generate_signals(df, vol_win, vol_mult, recovery_frac, exit_mult):
    ind = indicators(df, vol_win, vol_mult, recovery_frac, exit_mult)

    entry_condition = (
        ind["extreme_range_prev"]
        & ind["recovered_close_prev"]
        & ind["is_lowest_low_prev"]
    )

    entries = entry_condition.fillna(False)

    rng = df["high"] - df["low"]
    exit_vol_condition = rng < ind["exit_threshold"]

    close = df["close"]
    entry_bar_low = ind["low_prev"].where(entries)
    stop_level = entry_bar_low.ffill()

    in_position = pd.Series(False, index=df.index)
    stop_breach = pd.Series(False, index=df.index)
    current_stop = np.nan
    holding = False

    entries_arr = entries.to_numpy()
    exit_vol_arr = exit_vol_condition.to_numpy()
    close_arr = close.to_numpy()
    stop_level_arr = stop_level.to_numpy()

    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if holding:
            if close_arr[i] < current_stop:
                exits_arr[i] = True
                holding = False
            elif exit_vol_arr[i]:
                exits_arr[i] = True
                holding = False
        if entries_arr[i] and not holding:
            holding = True
            current_stop = stop_level_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits