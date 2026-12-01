import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_mult": (1.2, 3.2, "float"),
    "close_pos": (0.1, 0.5, "float"),
    "atr_len": (10, 70, "int"),
    "ema_len": (8, 60, "int"),
}


def indicators(df, range_mult, close_pos, atr_len, ema_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr_prev = tr.rolling(atr_len).mean().shift(1)

    rng = (high - low).replace(0, np.nan)
    close_position = (close - low) / rng

    ema = close.ewm(span=ema_len, adjust=False).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_prev"] = atr_prev
    out["range_ratio"] = tr / atr_prev
    out["close_position"] = close_position
    out["ema"] = ema
    out["close_vs_ema"] = close - ema

    return out


def generate_signals(df, range_mult, close_pos, atr_len, ema_len):
    ind = indicators(df, range_mult, close_pos, atr_len, ema_len)

    range_expansion = ind["tr"] > (range_mult * ind["atr_prev"])
    sunk_close = ind["close_position"] < close_pos
    below_ema = df["close"] < ind["ema"]

    entries = (range_expansion & sunk_close & below_ema).fillna(False)

    recovered_level = df["close"] > ind["ema"]
    vol_normalized = ind["tr"] < ind["atr_prev"]
    exits = (recovered_level | vol_normalized).fillna(False)

    return entries, exits