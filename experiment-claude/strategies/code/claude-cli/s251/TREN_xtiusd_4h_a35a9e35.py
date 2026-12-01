import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast": (5, 30, "int"),
    "slow": (20, 80, "int"),
    "slope_bars": (3, 20, "int"),
    "exit_bars": (5, 40, "int"),
}


def indicators(df, fast, slow, slope_bars, exit_bars):
    close = df["close"]

    ma_fast = close.rolling(window=fast).mean()
    ma_slow = close.rolling(window=slow).mean()

    slope_slow = ma_slow - ma_slow.shift(slope_bars)

    lowest_exit = close.rolling(window=exit_bars).min()

    out = pd.DataFrame(index=df.index)
    out["ma_fast"] = ma_fast
    out["ma_slow"] = ma_slow
    out["slope_slow"] = slope_slow
    out["lowest_exit"] = lowest_exit
    out["close"] = close
    return out


def generate_signals(df, fast, slow, slope_bars, exit_bars):
    ind = indicators(df, fast, slow, slope_bars, exit_bars)

    ma_fast = ind["ma_fast"]
    ma_slow = ind["ma_slow"]
    slope_slow = ind["slope_slow"]
    lowest_exit = ind["lowest_exit"]
    close = ind["close"]

    cross_up = (ma_fast > ma_slow) & (ma_fast.shift(1) <= ma_slow.shift(1))
    cross_down = (ma_fast < ma_slow) & (ma_fast.shift(1) >= ma_slow.shift(1))

    slope_positive = slope_slow > 0
    close_above_both = (close > ma_fast) & (close > ma_slow)

    entries = cross_up & slope_positive & close_above_both
    entries = entries.fillna(False)

    exit_below_low = close < lowest_exit.shift(1)

    exits = cross_down | exit_below_low
    exits = exits.fillna(False)

    return entries, exits