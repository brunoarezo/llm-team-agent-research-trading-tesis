import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_len": (10, 60, "int"),
    "squeeze_len": (3, 15, "int"),
    "squeeze_ma": (10, 40, "int"),
    "squeeze_mult": (0.5, 1.2, "float"),
    "exit_len": (3, 20, "int"),
}

def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr

def indicators(df, donchian_len, squeeze_len, squeeze_ma, squeeze_mult, exit_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high_prev = high.rolling(donchian_len).max().shift(1)
    donchian_low_exit_prev = low.rolling(exit_len).min().shift(1)

    tr = _true_range(df)
    atr_short = tr.rolling(squeeze_len).mean()
    atr_long = tr.rolling(squeeze_ma).mean()

    atr_short_prev = atr_short.shift(1)
    atr_long_prev = atr_long.shift(1)

    squeeze_ratio = atr_short_prev / atr_long_prev
    is_squeezed = squeeze_ratio < squeeze_mult

    out = pd.DataFrame(index=df.index)
    out["donchian_high_prev"] = donchian_high_prev
    out["donchian_low_exit_prev"] = donchian_low_exit_prev
    out["atr_short_prev"] = atr_short_prev
    out["atr_long_prev"] = atr_long_prev
    out["squeeze_ratio"] = squeeze_ratio
    out["is_squeezed"] = is_squeezed.astype(float)
    out["close"] = close

    return out

def generate_signals(df, donchian_len, squeeze_len, squeeze_ma, squeeze_mult, exit_len):
    ind = indicators(df, donchian_len, squeeze_len, squeeze_ma, squeeze_mult, exit_len)

    breakout = df["close"] > ind["donchian_high_prev"]
    squeezed = ind["is_squeezed"] > 0.5

    entries = (breakout & squeezed).fillna(False)

    exits = (df["close"] < ind["donchian_low_exit_prev"]).fillna(False)

    valid = ind["donchian_high_prev"].notna() & ind["donchian_low_exit_prev"].notna() & ind["atr_long_prev"].notna()
    entries = entries & valid
    exits = exits & valid

    return entries, exits