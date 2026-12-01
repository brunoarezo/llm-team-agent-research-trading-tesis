import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 100, "int"),
    "atr_n": (7, 28, "int"),
    "atr_ratio": (0.8, 1.5, "float"),
    "exit_n": (5, 40, "int"),
}


def indicators(df, donchian_n, atr_n, atr_ratio, exit_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    donchian_high_prev = high.shift(1).rolling(donchian_n).max()
    donchian_low_exit_prev = low.shift(1).rolling(exit_n).min()
    donchian_mid = close.rolling(donchian_n).mean()

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n).mean()
    atr_baseline = atr.rolling(atr_n * 3).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_prev"] = donchian_high_prev
    out["donchian_low_exit_prev"] = donchian_low_exit_prev
    out["donchian_mid"] = donchian_mid
    out["atr"] = atr
    out["atr_baseline"] = atr_baseline
    out["atr_ratio_value"] = atr / atr_baseline
    return out


def generate_signals(df, donchian_n, atr_n, atr_ratio, exit_n):
    ind = indicators(df, donchian_n, atr_n, atr_ratio, exit_n)
    close = df["close"]

    breakout = close > ind["donchian_high_prev"]
    expansion = ind["atr_ratio_value"] > atr_ratio
    entries = (breakout & expansion).fillna(False)

    exit_low = close < ind["donchian_low_exit_prev"]
    exit_mid = close < ind["donchian_mid"]
    exits = (exit_low | exit_mid).fillna(False)

    return entries, exits