import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (8, 40, "int"),
    "exp_mult": (1.1, 2.5, "float"),
    "upper_third": (0.55, 0.85, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, atr_n, exp_mult, upper_third, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    rng_ratio = rng / atr

    close_pos = (close - low) / rng.replace(0, np.nan)

    sma = close.rolling(atr_n, min_periods=atr_n).mean()

    close_ref = close.shift(atr_n)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["range"] = rng
    out["range_ratio"] = rng_ratio
    out["close_pos"] = close_pos
    out["sma_atr_n"] = sma
    out["close_ref"] = close_ref

    return out


def generate_signals(df, atr_n, exp_mult, upper_third, hold_bars):
    ind = indicators(df, atr_n, exp_mult, upper_third, hold_bars)

    rng_ratio = ind["range_ratio"]
    close_pos = ind["close_pos"]
    sma = ind["sma_atr_n"]
    close_ref = ind["close_ref"]
    close = df["close"]

    expansion_now = rng_ratio > exp_mult
    expansion_prev = rng_ratio.shift(1) > exp_mult

    two_bar_expansion = expansion_now & expansion_prev
    strong_close = close_pos > upper_third
    momentum_ok = close > close_ref

    entries = (two_bar_expansion & strong_close & momentum_ok).fillna(False)

    below_sma = (close < sma).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    below_arr = below_sma.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    bars_in_trade = -1
    in_position = False

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if below_arr[i] or bars_in_trade >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = -1

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits