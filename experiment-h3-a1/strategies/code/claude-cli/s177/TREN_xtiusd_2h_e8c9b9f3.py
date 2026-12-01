import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_donchian": (10, 60, "int"),
    "n_salida": (5, 40, "int"),
    "atr_n": (7, 30, "int"),
    "atr_ref": (20, 100, "int"),
    "mult_exp": (0.8, 1.6, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_donchian, n_salida, atr_n, atr_ref, mult_exp):
    donchian_high = df["high"].rolling(n_donchian).max().shift(1)
    donchian_low_exit = df["low"].rolling(n_salida).min().shift(1)

    tr = _true_range(df)
    atr = tr.rolling(atr_n).mean()
    atr_avg_ref = atr.rolling(atr_ref).mean()
    atr_expansion = atr_avg_ref * mult_exp

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["atr"] = atr
    out["atr_avg_ref"] = atr_avg_ref
    out["atr_expansion_threshold"] = atr_expansion
    return out


def generate_signals(df, n_donchian, n_salida, atr_n, atr_ref, mult_exp):
    ind = indicators(df, n_donchian, n_salida, atr_n, atr_ref, mult_exp)

    breakout = df["close"] > ind["donchian_high"]
    expansion = ind["atr"] > ind["atr_expansion_threshold"]

    entries = (breakout & expansion).fillna(False)

    exit_channel = df["close"] < ind["donchian_low_exit"]
    exits = exit_channel.fillna(False)

    return entries, exits