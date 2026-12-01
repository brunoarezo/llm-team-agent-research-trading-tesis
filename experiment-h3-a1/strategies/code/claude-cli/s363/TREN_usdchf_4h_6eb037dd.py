import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_rapida": (5, 30, "int"),
    "ma_lenta": (20, 80, "int"),
    "atr_n": (7, 28, "int"),
    "vol_mult": (0.8, 1.6, "float"),
    "canal_n": (10, 50, "int"),
}


def indicators(df, ma_rapida, ma_lenta, atr_n, vol_mult, canal_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_fast = close.rolling(ma_rapida).mean()
    ma_slow = close.rolling(ma_lenta).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n).mean()
    atr_avg = atr.rolling(atr_n * 4).mean()
    atr_threshold = vol_mult * atr_avg

    donchian_low = low.shift(1).rolling(canal_n).min()

    out = pd.DataFrame(
        {
            "ma_fast": ma_fast,
            "ma_slow": ma_slow,
            "atr": atr,
            "atr_avg": atr_avg,
            "atr_threshold": atr_threshold,
            "donchian_low": donchian_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_rapida, ma_lenta, atr_n, vol_mult, canal_n):
    ind = indicators(df, ma_rapida, ma_lenta, atr_n, vol_mult, canal_n)

    ma_fast = ind["ma_fast"]
    ma_slow = ind["ma_slow"]
    atr = ind["atr"]
    atr_threshold = ind["atr_threshold"]
    donchian_low = ind["donchian_low"]

    ma_fast_prev = ma_fast.shift(1)
    ma_slow_prev = ma_slow.shift(1)

    cross_up = (ma_fast_prev <= ma_slow_prev) & (ma_fast > ma_slow)
    cross_down = (ma_fast_prev >= ma_slow_prev) & (ma_fast < ma_slow)

    vol_expanded = atr > atr_threshold

    entries = cross_up & vol_expanded
    exits = cross_down | (df["close"] < donchian_low)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits