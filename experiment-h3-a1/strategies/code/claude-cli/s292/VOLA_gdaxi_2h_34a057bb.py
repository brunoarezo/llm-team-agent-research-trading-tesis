import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 30, "int"),
    "range_mult": (1.2, 2.5, "float"),
    "close_band": (0.2, 0.45, "float"),
    "regime_cap": (1.2, 2.5, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, atr_n, range_mult, close_band, regime_cap, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    rng = high - low

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    atr_median_250 = atr.rolling(250, min_periods=atr_n).median()

    range_ratio = rng / atr

    close_pos = (close - low) / rng.replace(0, np.nan)

    regime_ratio = atr / atr_median_250

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["atr"] = atr
    out["atr_median_250"] = atr_median_250
    out["range_ratio"] = range_ratio
    out["close_pos"] = close_pos
    out["regime_ratio"] = regime_ratio
    return out


def generate_signals(df, atr_n, range_mult, close_band, regime_cap, hold_max):
    ind = indicators(df, atr_n, range_mult, close_band, regime_cap, hold_max)

    range_ratio = ind["range_ratio"]
    close_pos = ind["close_pos"]
    regime_ratio = ind["regime_ratio"]
    high = df["high"]

    lower_bound = 0.5 - close_band / 2.0
    upper_bound = 0.5 + close_band / 2.0

    valid = range_ratio.notna() & close_pos.notna() & regime_ratio.notna()

    entries = (
        valid
        & (range_ratio > range_mult)
        & (close_pos >= lower_bound)
        & (close_pos <= upper_bound)
        & (regime_ratio < regime_cap)
    )

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_vals = high.to_numpy()

    for i in entry_idx:
        signal_high = high_vals[i]
        end = min(i + hold_max, n - 1)
        exit_pos = None
        for j in range(i + 1, end + 1):
            if high_vals[j] > signal_high:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = end
        exits.iloc[exit_pos] = True

    return entries, exits