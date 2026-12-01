import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "tick_n": (10, 80, "int"),
    "tick_mult": (0.3, 0.9, "float"),
    "atr_n": (5, 40, "int"),
    "k_atr": (0.5, 2.5, "float"),
    "hold_bars": (2, 24, "int"),
}


def indicators(df, tick_n, tick_mult, atr_n, k_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    vol_avg = volume.rolling(tick_n, min_periods=tick_n).mean()
    vol_threshold = vol_avg * tick_mult

    bar_return = close.pct_change(1)
    down_move_size = (-bar_return) * prev_close

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["vol_avg"] = vol_avg
    out["vol_threshold"] = vol_threshold
    out["bar_return"] = bar_return
    out["down_move_size"] = down_move_size
    out["atr_threshold"] = atr * k_atr
    return out


def generate_signals(df, tick_n, tick_mult, atr_n, k_atr, hold_bars):
    ind = indicators(df, tick_n, tick_mult, atr_n, k_atr, hold_bars)
    volume = df["volume"]

    low_activity = volume < ind["vol_threshold"]
    down_shock = (ind["bar_return"] < 0) & (ind["down_move_size"] > ind["atr_threshold"])

    valid = ind["vol_avg"].notna() & ind["atr"].notna() & ind["bar_return"].notna()

    entries = (low_activity & down_shock & valid).fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    n = len(df)
    exit_positions = entry_idx + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits