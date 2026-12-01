import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_rapida": (5, 30, "int"),
    "ma_lenta": (20, 100, "int"),
    "atr_n": (5, 30, "int"),
    "atr_mult": (0.6, 1.6, "float"),
}


def indicators(df, ma_rapida, ma_lenta, atr_n, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_fast = close.rolling(ma_rapida).mean()
    ma_slow = close.rolling(ma_lenta).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(atr_n).mean()
    atr_mean_long = atr.rolling(200).mean()
    atr_threshold = atr_mean_long * atr_mult

    channel_low = low.rolling(ma_rapida).min()

    out = pd.DataFrame(
        {
            "ma_fast": ma_fast,
            "ma_slow": ma_slow,
            "atr": atr,
            "atr_mean_long": atr_mean_long,
            "atr_threshold": atr_threshold,
            "channel_low": channel_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_rapida, ma_lenta, atr_n, atr_mult):
    ind = indicators(df, ma_rapida, ma_lenta, atr_n, atr_mult)
    close = df["close"]

    ma_fast = ind["ma_fast"]
    ma_slow = ind["ma_slow"]
    atr = ind["atr"]
    atr_threshold = ind["atr_threshold"]
    channel_low = ind["channel_low"]

    ma_fast_prev = ma_fast.shift(1)
    ma_slow_prev = ma_slow.shift(1)

    cross_up = (ma_fast > ma_slow) & (ma_fast_prev <= ma_slow_prev)
    cross_down = (ma_fast < ma_slow) & (ma_fast_prev >= ma_slow_prev)

    expansion_filter = atr > atr_threshold

    entries = cross_up & expansion_filter
    channel_break = close < channel_low
    exits = cross_down | channel_break

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits