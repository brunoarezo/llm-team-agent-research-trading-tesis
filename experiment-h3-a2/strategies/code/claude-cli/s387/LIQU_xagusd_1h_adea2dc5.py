import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hold_bars": (3, 20, "int"),
    "target_mult": (0.5, 3.0, "float"),
    "close_pos_thresh": (0.55, 0.90, "float"),
}


def indicators(df, hold_bars, target_mult, close_pos_thresh):
    eps = 1e-9
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    rng = high - low
    rng_prev1 = rng.shift(1)
    rng_prev2 = rng.shift(2)

    close_prev1 = close.shift(1)
    close_prev2 = close.shift(2)
    close_prev3 = close.shift(3)

    down_seq = (close_prev2 < close_prev3) & (close_prev1 < close_prev2)

    close_pos = (close - low) / (rng + eps)

    bullish_bar = close > open_

    rng_expansion = rng > np.maximum(rng_prev1, rng_prev2)

    rng_mean = (rng_prev1 + rng_prev2) / 2.0

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["range_prev1"] = rng_prev1
    out["range_prev2"] = rng_prev2
    out["down_seq"] = down_seq.astype(float)
    out["close_pos"] = close_pos
    out["bullish_bar"] = bullish_bar.astype(float)
    out["rng_expansion"] = rng_expansion.astype(float)
    out["rng_mean_prev2"] = rng_mean

    return out


def generate_signals(df, hold_bars, target_mult, close_pos_thresh):
    eps = 1e-9
    ind = indicators(df, hold_bars, target_mult, close_pos_thresh)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    setup = (
        (ind["down_seq"] > 0.5)
        & (ind["bullish_bar"] > 0.5)
        & (ind["close_pos"] > close_pos_thresh)
        & (ind["rng_expansion"] > 0.5)
    )

    entries = setup.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.values)

    for i in entry_idx:
        entry_high = high.iloc[i]
        rng_mean_val = ind["rng_mean_prev2"].iloc[i]
        if pd.isna(rng_mean_val):
            rng_mean_val = 0.0
        target_price = entry_high + rng_mean_val * target_mult

        exit_pos = None
        max_j = min(i + hold_bars, n - 1)
        for j in range(i + 1, max_j + 1):
            if close.iloc[j] > target_price:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = max_j

        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits