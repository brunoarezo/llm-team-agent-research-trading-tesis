import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (120, 400, "int"),
    "entry_pos": (0.65, 0.92, "float"),
    "exit_pos": (0.25, 0.55, "float"),
    "fast_ma": (20, 80, "int"),
    "slow_ma": (120, 300, "int"),
}


def indicators(df, lookback, entry_pos, exit_pos, fast_ma, slow_ma):
    close = df["close"]

    roll_max = close.rolling(window=lookback, min_periods=lookback).max()
    roll_min = close.rolling(window=lookback, min_periods=lookback).min()
    rng = roll_max - roll_min

    pos = (close - roll_min) / rng.replace(0.0, np.nan)

    ma_fast = close.rolling(window=fast_ma, min_periods=fast_ma).mean()
    ma_slow = close.rolling(window=slow_ma, min_periods=slow_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["roll_max"] = roll_max
    out["roll_min"] = roll_min
    out["pos"] = pos
    out["ma_fast"] = ma_fast
    out["ma_slow"] = ma_slow
    out["trend_up"] = ma_fast > ma_slow

    return out


def generate_signals(df, lookback, entry_pos, exit_pos, fast_ma, slow_ma):
    ind = indicators(df, lookback, entry_pos, exit_pos, fast_ma, slow_ma)

    pos = ind["pos"]
    pos_prev = pos.shift(1)

    trend_up = ind["trend_up"].fillna(False)

    cross_up = (pos_prev <= entry_pos) & (pos > entry_pos)
    entries = cross_up & trend_up
    entries = entries.fillna(False)

    below_exit_pos = pos < exit_pos
    below_fast_ma = df["close"] < ind["ma_fast"]

    exits = (below_exit_pos | below_fast_ma).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits