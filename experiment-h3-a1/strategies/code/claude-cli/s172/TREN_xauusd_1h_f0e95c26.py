import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_n": (50, 250, "int"),
    "slope_n": (5, 50, "int"),
    "fast_n": (5, 40, "int"),
    "exit_bars": (1, 10, "int"),
    "hold_max": (20, 300, "int"),
}


def indicators(df, slow_n, slope_n, fast_n, exit_bars, hold_max):
    close = df["close"]

    sma_slow = close.rolling(window=slow_n, min_periods=slow_n).mean()
    sma_fast = close.rolling(window=fast_n, min_periods=fast_n).mean()
    slope_slow = sma_slow - sma_slow.shift(slope_n)
    dist_close_fast = close - sma_fast
    dist_close_slow = close - sma_slow

    out = pd.DataFrame(
        {
            "sma_slow": sma_slow,
            "sma_fast": sma_fast,
            "slope_slow": slope_slow,
            "dist_close_fast": dist_close_fast,
            "dist_close_slow": dist_close_slow,
        },
        index=df.index,
    )
    return out


def generate_signals(df, slow_n, slope_n, fast_n, exit_bars, hold_max):
    close = df["close"]
    n = len(df)

    sma_slow = close.rolling(window=slow_n, min_periods=slow_n).mean()
    sma_fast = close.rolling(window=fast_n, min_periods=fast_n).mean()
    slope_slow = sma_slow - sma_slow.shift(slope_n)

    trend_up = close > sma_slow
    slope_positive = slope_slow > 0
    prev_below_fast = close.shift(1) < sma_fast.shift(1)
    cross_up = (close > sma_fast) & prev_below_fast

    entries = (trend_up & slope_positive & cross_up).fillna(False).astype(bool)

    below_fast = (close < sma_fast).fillna(False)
    consecutive_below = below_fast.rolling(window=exit_bars, min_periods=exit_bars).sum()
    exit_cross = (consecutive_below >= exit_bars).fillna(False)

    bar_pos = pd.Series(np.arange(n, dtype=float), index=df.index)
    entry_pos_raw = np.where(entries.to_numpy(), bar_pos.to_numpy(), np.nan)
    entry_pos = pd.Series(entry_pos_raw, index=df.index)
    last_entry_pos = entry_pos.ffill()
    has_open_ref = last_entry_pos.notna()

    bars_since_entry = bar_pos - last_entry_pos
    exit_hold = (has_open_ref & (bars_since_entry >= hold_max)).fillna(False)

    exits = ((exit_cross | exit_hold) & has_open_ref).fillna(False).astype(bool)

    return entries, exits