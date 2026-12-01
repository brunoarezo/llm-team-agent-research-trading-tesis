import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k": (1.5, 4.0, "float"),
    "lower_frac": (0.15, 0.5, "float"),
    "n_ma": (5, 40, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, atr_n, k, lower_frac, n_ma, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(window=atr_n, min_periods=atr_n).mean()

    bar_range = high - low
    range_ratio = bar_range / atr

    close_position = (close - low) / bar_range.replace(0, np.nan)

    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_ratio"] = range_ratio
    out["close_position"] = close_position
    out["ma"] = ma
    out["threshold_k"] = k
    out["lower_frac_ref"] = lower_frac
    out["hold_max_ref"] = float(hold_max)

    return out


def generate_signals(df, atr_n, k, lower_frac, n_ma, hold_max):
    ind = indicators(df, atr_n, k, lower_frac, n_ma, hold_max)

    close = df["close"]

    expansion = ind["range_ratio"] > k
    lower_close = ind["close_position"] < lower_frac

    entries = expansion & lower_close
    entries = entries.fillna(False)

    normalized = close > ind["ma"]
    normalized = normalized.fillna(False)

    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_idx_pos = -1

    entries_arr = entries.to_numpy()
    normalized_arr = normalized.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if normalized_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0
            entry_idx_pos = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits