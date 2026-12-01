import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_break": (10, 60, "int"),
    "n_tend": (20, 100, "int"),
    "atr_period": (10, 30, "int"),
    "exp_mult": (1.0, 2.5, "float"),
}


def indicators(df, n_break, n_tend, atr_period, exp_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)

    breakout_high = close.shift(1).rolling(n_break).max()
    exit_low = close.shift(1).rolling(max(n_break // 2, 1)).min()

    tend_ma = close.rolling(n_tend).mean()

    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.rolling(atr_period).mean()
    atr_threshold = atr * exp_mult

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["atr_threshold"] = atr_threshold
    out["breakout_high"] = breakout_high
    out["exit_low"] = exit_low
    out["tend_ma"] = tend_ma
    out["close"] = close

    return out


def generate_signals(df, n_break, n_tend, atr_period, exp_mult):
    ind = indicators(df, n_break, n_tend, atr_period, exp_mult)

    close = df["close"]

    valid = (
        ind["breakout_high"].notna()
        & ind["tend_ma"].notna()
        & ind["atr_threshold"].notna()
        & ind["exit_low"].notna()
    )

    entries = (
        (close > ind["breakout_high"])
        & (close > ind["tend_ma"])
        & (ind["true_range"] > ind["atr_threshold"])
        & valid
    ).fillna(False)

    exits = (
        (close < ind["exit_low"]) | (close < ind["tend_ma"])
    ).fillna(False)

    return entries, exits