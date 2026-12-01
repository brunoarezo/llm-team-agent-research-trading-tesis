import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_fast": (5, 30, "int"),
    "sma_slow": (30, 100, "int"),
    "hold_bars": (3, 40, "int"),
}


def indicators(df, sma_fast, sma_slow, hold_bars):
    close = df["close"]
    open_ = df["open"]

    sma_fast_val = close.rolling(window=sma_fast, min_periods=sma_fast).mean()
    sma_slow_val = close.rolling(window=sma_slow, min_periods=sma_slow).mean()

    prev_open = open_.shift(1)
    prev_close = close.shift(1)
    prev_bar_bearish = (prev_close < prev_open).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast_val
    out["sma_slow"] = sma_slow_val
    out["prev_bar_bearish"] = prev_bar_bearish
    out["close_below_sma_fast"] = (close < sma_fast_val).astype(float)
    out["close_above_sma_slow"] = (close > sma_slow_val).astype(float)

    return out


def generate_signals(df, sma_fast, sma_slow, hold_bars):
    close = df["close"]
    open_ = df["open"]

    sma_fast_val = close.rolling(window=sma_fast, min_periods=sma_fast).mean()
    sma_slow_val = close.rolling(window=sma_slow, min_periods=sma_slow).mean()

    prev_open = open_.shift(1)
    prev_close = close.shift(1)
    prev_bar_bearish = prev_close < prev_open

    entries = (
        prev_bar_bearish
        & (close < sma_fast_val)
        & (close > sma_slow_val)
    ).fillna(False)

    regime_break = (close < sma_slow_val).fillna(False)

    exits = pd.Series(False, index=df.index)
    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())

    exit_mask = np.zeros(n, dtype=bool)
    for i in entry_idx:
        exit_time_idx = min(i + hold_bars, n - 1)
        exit_mask[exit_time_idx] = True

    regime_break_arr = regime_break.to_numpy()
    for i in entry_idx:
        end = min(i + hold_bars, n - 1)
        segment = regime_break_arr[i + 1:end + 1]
        break_positions = np.flatnonzero(segment)
        if break_positions.size > 0:
            first_break = i + 1 + break_positions[0]
            exit_mask[first_break] = True

    exits = pd.Series(exit_mask, index=df.index)

    return entries, exits