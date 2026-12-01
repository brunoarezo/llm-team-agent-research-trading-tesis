import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_mult": (1.2, 3.0, "float"),
    "lookback": (20, 80, "int"),
    "hold_max": (5, 40, "int"),
    "exit_vol_mult": (0.5, 1.2, "float"),
}


def indicators(df, vol_mult, lookback, hold_max, exit_vol_mult):
    rng = df["high"] - df["low"]
    avg_range = rng.rolling(lookback, min_periods=lookback).mean()
    avg_range_prev = avg_range.shift(1)

    is_expansion = (rng > vol_mult * avg_range_prev) & (df["close"] < df["open"])

    low_prev = df["low"].shift(1)
    close_prev = df["close"].shift(1)
    confirms = (df["low"] >= low_prev) & (df["close"] > close_prev)

    expansion_two_bars_ago = is_expansion.shift(2)
    confirmation_bar = confirms.shift(1) & expansion_two_bars_ago.shift(1)

    expansion_high = df["high"].shift(2)
    expansion_low = df["low"].shift(2)

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["avg_range_prev"] = avg_range_prev
    out["is_expansion"] = is_expansion.astype(float)
    out["confirms"] = confirms.astype(float)
    out["setup_ready"] = confirmation_bar.astype(float)
    out["expansion_high"] = expansion_high
    out["expansion_low"] = expansion_low
    return out


def generate_signals(df, vol_mult, lookback, hold_max, exit_vol_mult):
    ind = indicators(df, vol_mult, lookback, hold_max, exit_vol_mult)

    entries = ind["setup_ready"].fillna(0).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    rng = ind["range"]
    avg_range_prev = ind["avg_range_prev"]
    expansion_high = ind["expansion_high"]
    expansion_low = ind["expansion_low"]

    in_position = False
    bars_held = 0
    target_high = np.nan
    stop_low = np.nan

    entry_idx_positions = np.flatnonzero(entries.values)
    entry_set = set(entry_idx_positions.tolist())

    for i in range(n):
        if not in_position:
            if i in entry_set:
                in_position = True
                bars_held = 0
                target_high = expansion_high.iloc[i]
                stop_low = expansion_low.iloc[i]
            continue

        bars_held += 1
        close_i = df["close"].iloc[i]
        range_i = rng.iloc[i]
        avgr_i = avg_range_prev.iloc[i]

        should_exit = False
        if not np.isnan(target_high) and close_i >= target_high:
            should_exit = True
        if not np.isnan(avgr_i) and range_i < exit_vol_mult * avgr_i:
            should_exit = True
        if bars_held >= hold_max:
            should_exit = True
        if not np.isnan(stop_low) and close_i < stop_low:
            should_exit = True

        if should_exit:
            exits.iloc[i] = True
            in_position = False
            bars_held = 0
            target_high = np.nan
            stop_low = np.nan

    return entries, exits