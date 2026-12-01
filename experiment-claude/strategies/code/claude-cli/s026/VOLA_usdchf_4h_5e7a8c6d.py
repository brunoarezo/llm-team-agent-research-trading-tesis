import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (7, 28, "int"),
    "k_exp": (1.3, 3.5, "float"),
    "k_comp": (0.5, 1.1, "float"),
    "hold_bars": (2, 12, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, n_atr, k_exp, k_comp, hold_bars):
    tr = _true_range(df)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean().shift(1)

    expansion_ratio = tr / atr
    bearish_bar = df["close"] < df["open"]

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["expansion_ratio"] = expansion_ratio
    out["bearish_bar"] = bearish_bar.astype(float)
    out["expansion_trigger"] = (expansion_ratio > k_exp).astype(float)
    out["compression_trigger"] = (expansion_ratio < k_comp).astype(float)
    return out


def generate_signals(df, n_atr, k_exp, k_comp, hold_bars):
    tr = _true_range(df)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean().shift(1)

    expansion_ratio = tr / atr
    bearish_bar = df["close"] < df["open"]

    entries = (expansion_ratio > k_exp) & bearish_bar & atr.notna()

    compression = expansion_ratio < k_comp

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    compression_arr = compression.to_numpy()

    in_position = False
    bars_since_entry = 0
    exit_positions = []

    entry_pos_set = set(entry_idx.tolist())

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if compression_arr[i] or bars_since_entry >= hold_bars:
                exit_positions.append(i)
                in_position = False
                bars_since_entry = 0

        if i in entry_pos_set and not in_position:
            in_position = True
            bars_since_entry = 0

    if exit_positions:
        exits.iloc[exit_positions] = True

    return entries, exits