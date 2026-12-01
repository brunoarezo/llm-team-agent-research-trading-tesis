import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_trend": (20, 120, "int"),
    "atr_n": (5, 30, "int"),
    "k_atr": (1.2, 3.0, "float"),
    "lower_quartile": (0.10, 0.40, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, n_trend, atr_n, k_atr, lower_quartile, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(n_trend).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    bar_range = high - low
    range_ratio = bar_range / atr

    close_position = (close - low) / bar_range.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_ratio"] = range_ratio
    out["close_position"] = close_position
    return out


def generate_signals(df, n_trend, atr_n, k_atr, lower_quartile, hold_bars):
    close = df["close"]
    high = df["high"]

    ind = indicators(df, n_trend, atr_n, k_atr, lower_quartile, hold_bars)

    uptrend = close > ind["sma_trend"]
    panic_range = ind["range_ratio"] > k_atr
    lower_close = ind["close_position"] < lower_quartile
    down_bar = close < close.shift(1)

    entries = uptrend & panic_range & lower_close & down_bar
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_vals = high.to_numpy()

    for i in entry_idx:
        entry_high = high_vals[i]
        time_exit = min(i + hold_bars, n - 1)
        exit_pos = time_exit

        for j in range(i + 1, min(i + hold_bars + 1, n)):
            if high_vals[j] > entry_high:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits