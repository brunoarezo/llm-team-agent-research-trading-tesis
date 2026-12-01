import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_down": (2, 8, "int"),
    "atr_ratio": (0.3, 1.2, "float"),
    "atr_period": (20, 80, "int"),
    "banda_n": (10, 60, "int"),
    "exit_ma": (3, 25, "int"),
}


def indicators(df, n_down, atr_ratio, atr_period, banda_n, exit_ma):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_50 = true_range.rolling(atr_period, min_periods=atr_period).mean()

    down_streak = (close < close.shift(1)).astype(int)
    consecutive_down = down_streak.groupby(
        (down_streak != down_streak.shift(1)).cumsum()
    ).cumsum()
    consecutive_down = consecutive_down.where(down_streak == 1, 0)

    avg_tr_streak = true_range.rolling(n_down, min_periods=n_down).mean()

    ma_banda = close.rolling(banda_n, min_periods=banda_n).mean()
    ma_exit = close.rolling(exit_ma, min_periods=exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr_50"] = atr_50
    out["consecutive_down"] = consecutive_down
    out["avg_tr_streak"] = avg_tr_streak
    out["atr_ratio_value"] = avg_tr_streak / atr_50
    out["ma_banda"] = ma_banda
    out["ma_exit"] = ma_exit
    out["close"] = close

    return out


def generate_signals(df, n_down, atr_ratio, atr_period, banda_n, exit_ma):
    ind = indicators(df, n_down, atr_ratio, atr_period, banda_n, exit_ma)

    close = df["close"]

    cond_down_streak = ind["consecutive_down"] >= n_down
    cond_range_contraction = ind["atr_ratio_value"] < atr_ratio
    cond_below_band = close < ind["ma_banda"]

    entries = cond_down_streak & cond_range_contraction & cond_below_band
    entries = entries.fillna(False)

    exits = close > ind["ma_exit"]
    exits = exits.fillna(False)

    return entries, exits