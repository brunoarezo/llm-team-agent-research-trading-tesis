import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (10, 40, "int"),
    "range_mult": (1.2, 2.5, "float"),
    "close_pos": (0.5, 0.9, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, atr_n, range_mult, close_pos, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low
    avg_range = bar_range.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    range_ratio = bar_range / avg_range

    denom = bar_range.replace(0.0, np.nan)
    close_position = (close - low) / denom

    close_up = close > close.shift(1)

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["range_ratio"] = range_ratio
    out["close_position"] = close_position
    out["close_up"] = close_up.astype(float)

    return out


def generate_signals(df, atr_n, range_mult, close_pos, hold_bars):
    ind = indicators(df, atr_n, range_mult, close_pos, hold_bars)

    expansion = ind["range_ratio"] > range_mult
    top_close = ind["close_position"] > close_pos
    higher_close = ind["close_up"] > 0.5

    entries = (expansion & top_close & higher_close).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"]
    low = df["low"]

    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        signal_low = low.iloc[i]
        time_exit_idx = min(i + hold_bars, n - 1)

        exit_pos = None
        for j in range(i + 1, n):
            if close.iloc[j] < signal_low:
                exit_pos = j
                break
            if j >= time_exit_idx:
                exit_pos = j
                break

        if exit_pos is not None:
            exits.iloc[exit_pos] = True

    return entries, exits