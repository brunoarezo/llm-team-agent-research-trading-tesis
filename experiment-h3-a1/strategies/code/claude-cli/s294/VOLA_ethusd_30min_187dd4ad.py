import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "exp_mult": (1.2, 3.0, "float"),
    "close_pos": (0.05, 0.4, "float"),
    "sma_n": (10, 60, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, atr_n, exp_mult, close_pos, sma_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    bar_range = high - low
    bar_range_safe = bar_range.replace(0, np.nan)

    is_expansion = bar_range > (exp_mult * atr)
    is_bearish = close < open_

    close_from_low = (close - low) / bar_range_safe
    lower_third_pos = close_from_low <= (1.0 / 3.0)
    absorption = close_from_low >= close_pos

    sma = close.rolling(sma_n, min_periods=sma_n).mean()
    below_sma = close < sma

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["close_from_low"] = close_from_low
    out["is_expansion"] = is_expansion.astype(bool)
    out["is_bearish"] = is_bearish.astype(bool)
    out["lower_third_pos"] = lower_third_pos.astype(bool)
    out["absorption"] = absorption.astype(bool)
    out["sma"] = sma
    out["below_sma"] = below_sma.astype(bool)

    return out


def generate_signals(df, atr_n, exp_mult, close_pos, sma_n, hold_max):
    ind = indicators(df, atr_n, exp_mult, close_pos, sma_n, hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    setup_bar = (
        ind["is_expansion"]
        & ind["is_bearish"]
        & ind["lower_third_pos"]
        & ind["absorption"]
        & ind["below_sma"]
    ).fillna(False)

    entries = setup_bar.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    trigger_high = np.nan
    trigger_low = np.nan
    target = np.nan
    stop = np.nan

    entries_arr = entries.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False
            if close_arr[i] > target:
                exit_now = True
            elif close_arr[i] < stop:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                target = np.nan
                stop = np.nan
            else:
                # cannot enter a new position while already in one
                continue

        if not in_position and entries_arr[i]:
            # the expansion bar is the previous bar (i-1)
            if i - 1 >= 0:
                exp_high = high_arr[i - 1]
                exp_low = low_arr[i - 1]
                target = (exp_high + exp_low) / 2.0
                stop = exp_low
                in_position = True
                bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits