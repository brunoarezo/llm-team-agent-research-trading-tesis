import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_n": (10, 60, "int"),
    "range_mult": (1.2, 2.5, "float"),
    "close_frac": (0.08, 0.30, "float"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, range_n, range_mult, close_frac, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low
    avg_range = bar_range.rolling(range_n, min_periods=range_n).mean().shift(1)

    midpoint = (high + low) / 2.0
    close_dev = (close - midpoint).abs()

    range_ratio = bar_range / avg_range
    close_dev_ratio = close_dev / bar_range.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["range_ratio"] = range_ratio
    out["midpoint"] = midpoint
    out["close_dev"] = close_dev
    out["close_dev_ratio"] = close_dev_ratio
    return out


def generate_signals(df, range_n, range_mult, close_frac, hold_bars):
    ind = indicators(df, range_n, range_mult, close_frac, hold_bars)

    expanded_range = ind["range_ratio"] > range_mult
    neutral_close = ind["close_dev_ratio"] < close_frac

    entries = (expanded_range & neutral_close).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    low = df["low"]

    entry_idx = np.flatnonzero(entries.to_numpy())
    signal_low = low.to_numpy()

    for idx in entry_idx:
        stop_level = signal_low[idx]
        exit_idx = min(idx + hold_bars, n - 1)
        # Comprobar stop estructural en las barras posteriores a la señal
        stop_hit = None
        end_search = min(idx + hold_bars, n - 1)
        for j in range(idx + 1, end_search + 1):
            if low.iloc[j] < stop_level:
                stop_hit = j
                break
        final_idx = stop_hit if stop_hit is not None else exit_idx
        if final_idx < n:
            exits.iloc[final_idx] = True

    return entries, exits