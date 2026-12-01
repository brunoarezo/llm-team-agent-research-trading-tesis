import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "range_mult": (1.2, 3.0, "float"),
    "close_pos": (0.5, 0.95, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, atr_n, range_mult, close_pos, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_range = high - low
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean().shift(1)

    close_position = (close - low) / bar_range.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["atr"] = atr
    out["close_position"] = close_position
    out["range_ratio"] = bar_range / atr
    return out


def generate_signals(df, atr_n, range_mult, close_pos, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, atr_n, range_mult, close_pos, hold_bars)

    prev_close = close.shift(1)

    expansion = ind["bar_range"] > (range_mult * ind["atr"])
    upper_close = ind["close_position"] > close_pos
    higher_close = close > prev_close

    signal_bar = expansion & upper_close & higher_close
    signal_bar = signal_bar.fillna(False)

    entries = signal_bar.shift(1)
    entries = entries.fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    signal_low = low.where(signal_bar)
    signal_low_active = signal_low.ffill()

    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        stop_level = signal_low_active.iloc[i - 1] if i - 1 >= 0 else np.nan
        time_exit_idx = min(i + hold_bars, n - 1)

        exit_pos = time_exit_idx
        for j in range(i, time_exit_idx + 1):
            if not np.isnan(stop_level) and close.iloc[j] < stop_level:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    exits = exits.astype(bool)
    entries = entries.astype(bool)

    return entries, exits