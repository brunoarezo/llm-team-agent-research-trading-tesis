import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corto": (3, 12, "int"),
    "n_largo": (15, 60, "int"),
    "ratio_compresion": (0.4, 0.95, "float"),
    "n_donchian": (10, 50, "int"),
    "mult_vol": (1.0, 2.5, "float"),
}


def _atr(df, n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, n_corto, n_largo, ratio_compresion, n_donchian, mult_vol):
    atr_corto = _atr(df, n_corto)
    atr_largo = _atr(df, n_largo)
    ratio_atr = atr_corto / atr_largo

    donchian_high = df["high"].rolling(n_donchian, min_periods=n_donchian).max().shift(1)

    n_mitad = max(2, n_donchian // 2)
    donchian_low_exit = df["low"].rolling(n_mitad, min_periods=n_mitad).min().shift(1)

    vol_media = df["volume"].rolling(50, min_periods=50).mean()

    out = pd.DataFrame(index=df.index)
    out["atr_corto"] = atr_corto
    out["atr_largo"] = atr_largo
    out["ratio_atr"] = ratio_atr
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["vol_media"] = vol_media
    return out


def generate_signals(df, n_corto, n_largo, ratio_compresion, n_donchian, mult_vol):
    ind = indicators(df, n_corto, n_largo, ratio_compresion, n_donchian, mult_vol)

    ratio_atr_prev = ind["ratio_atr"].shift(1)
    compresion = ratio_atr_prev < ratio_compresion

    ruptura = df["close"] > ind["donchian_high"]

    vol_confirmado = df["volume"] > (mult_vol * ind["vol_media"])

    entries = (compresion & ruptura & vol_confirmado).fillna(False)

    exits = (df["close"] < ind["donchian_low_exit"]).fillna(False)

    return entries, exits