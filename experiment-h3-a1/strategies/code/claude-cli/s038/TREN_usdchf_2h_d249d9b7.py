import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tend": (10, 100, "int"),
    "n_mom": (5, 40, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "n_atr": (5, 30, "int"),
}


def indicators(df, n_tend, n_mom, k_atr, n_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_tend = close.rolling(window=n_tend, min_periods=n_tend).mean()

    mom = close.pct_change(periods=n_mom)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    atr_threshold = k_atr * atr

    out = pd.DataFrame(
        {
            "ma_tend": ma_tend,
            "mom": mom,
            "atr": atr,
            "atr_threshold": atr_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_tend, n_mom, k_atr, n_atr):
    ind = indicators(df, n_tend, n_mom, k_atr, n_atr)
    close = df["close"]

    close_prev = close.shift(1)
    ma_tend_prev = ind["ma_tend"].shift(1)
    mom_prev = ind["mom"].shift(1)
    atr_threshold_prev = ind["atr_threshold"].shift(1)

    trend_up = close_prev > ma_tend_prev
    mom_positive = mom_prev > 0
    mom_strong = mom_prev > atr_threshold_prev

    entries = (trend_up & mom_positive & mom_strong).fillna(False)

    trend_down = close_prev < ma_tend_prev
    mom_negative = mom_prev < 0

    exits = (trend_down | mom_negative).fillna(False)

    return entries, exits