import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (12, 15, "int"),
    "window_bars": (3, 10, "int"),
    "push_k": (0.3, 2.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, entry_hour, window_bars, push_k, atr_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    window_return = close - close.shift(window_bars)

    window_high = high.rolling(window=window_bars, min_periods=window_bars).max()
    window_low = low.rolling(window=window_bars, min_periods=window_bars).min()
    window_range = window_high - window_low
    close_position = (close - window_low) / window_range.replace(0.0, np.nan)

    hour = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["window_return"] = window_return
    out["push_threshold"] = push_k * atr
    out["window_high"] = window_high
    out["window_low"] = window_low
    out["close_position"] = close_position
    out["hour"] = hour
    return out


def generate_signals(df, entry_hour, window_bars, push_k, atr_n, hold_bars):
    ind = indicators(df, entry_hour, window_bars, push_k, atr_n, hold_bars)

    is_entry_hour = ind["hour"] == entry_hour
    strong_push = ind["window_return"] > ind["push_threshold"]
    top_third = ind["close_position"] >= (2.0 / 3.0)

    valid = ind["atr"].notna() & ind["window_return"].notna() & ind["close_position"].notna()

    entries = is_entry_hour & strong_push & top_third & valid
    entries = entries.fillna(False)

    entry_positions = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    n = len(df)
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits