import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 60, "int"),
    "range_mult": (1.0, 4.0, "float"),
    "close_pos": (0.05, 0.45, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, atr_len, range_mult, close_pos, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(window=atr_len, min_periods=atr_len).mean()

    bar_range = high - low
    safe_range = bar_range.replace(0, np.nan)
    close_position = (close - low) / safe_range

    range_ratio = bar_range / atr
    midpoint = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_ratio"] = range_ratio
    out["close_position"] = close_position
    out["midpoint"] = midpoint

    return out


def generate_signals(df, atr_len, range_mult, close_pos, hold_bars):
    ind = indicators(df, atr_len, range_mult, close_pos, hold_bars)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    range_ratio = ind["range_ratio"]
    close_position = ind["close_position"]
    midpoint = ind["midpoint"]

    valid = range_ratio.notna() & close_position.notna()

    entry_condition = valid & (range_ratio > range_mult) & (close_position < close_pos)

    entries = entry_condition.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        entry_mid = midpoint.iloc[i]
        max_j = min(i + hold_bars, n - 1)
        exit_j = max_j

        for j in range(i + 1, max_j + 1):
            if close.iloc[j] >= entry_mid:
                exit_j = j
                break

        exits.iloc[exit_j] = True

    return entries, exits