import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_fast": (3, 10, "int"),
    "atr_slow": (15, 60, "int"),
    "compress_ratio": (0.4, 0.9, "float"),
    "donchian_len": (10, 40, "int"),
    "vol_mult": (1.1, 2.5, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_fast, atr_slow, compress_ratio, donchian_len, vol_mult):
    tr = _true_range(df)

    atr_fast_s = tr.rolling(atr_fast, min_periods=atr_fast).mean()
    atr_slow_s = tr.rolling(atr_slow, min_periods=atr_slow).mean()
    atr_ratio = atr_fast_s / atr_slow_s

    # Donchian high computed on PREVIOUS closes only (shifted by 1 to avoid lookahead)
    donchian_high = df["close"].shift(1).rolling(donchian_len, min_periods=donchian_len).max()
    donchian_low_exit = df["close"].shift(1).rolling(max(donchian_len // 2, 1), min_periods=max(donchian_len // 2, 1)).min()

    vol_sma = df["volume"].rolling(atr_slow, min_periods=atr_slow).mean()

    out = pd.DataFrame(index=df.index)
    out["atr_fast"] = atr_fast_s
    out["atr_slow"] = atr_slow_s
    out["atr_ratio"] = atr_ratio
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["vol_sma"] = vol_sma
    out["vol_ratio"] = df["volume"] / vol_sma
    return out


def generate_signals(df, atr_fast, atr_slow, compress_ratio, donchian_len, vol_mult):
    ind = indicators(df, atr_fast, atr_slow, compress_ratio, donchian_len, vol_mult)

    compressed_prev = (ind["atr_ratio"].shift(1) < compress_ratio)
    breakout = df["close"] > ind["donchian_high"]
    vol_confirm = df["volume"] > (vol_mult * ind["vol_sma"])

    entries = (compressed_prev & breakout & vol_confirm).fillna(False)

    exits = (df["close"] < ind["donchian_low_exit"]).fillna(False)

    return entries, exits