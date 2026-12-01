import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corto": (3, 15, "int"),
    "n_largo": (15, 60, "int"),
    "n_tendencia": (20, 100, "int"),
    "ratio_entrada": (0.45, 0.95, "float"),
    "ratio_salida": (1.1, 2.2, "float"),
}


def _true_range(df):
    close_prev = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - close_prev).abs()
    tr3 = (df["low"] - close_prev).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, n_corto, n_largo, n_tendencia, ratio_entrada, ratio_salida):
    tr = _true_range(df)

    atr_corto = tr.rolling(window=n_corto, min_periods=n_corto).mean()
    atr_largo = tr.rolling(window=n_largo, min_periods=n_largo).mean()
    ma_tendencia = df["close"].rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    ratio_vol = atr_corto / atr_largo

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_corto"] = atr_corto
    out["atr_largo"] = atr_largo
    out["ratio_vol"] = ratio_vol
    out["ma_tendencia"] = ma_tendencia
    out["umbral_entrada"] = ratio_entrada
    out["umbral_salida"] = atr_largo * ratio_salida

    return out


def generate_signals(df, n_corto, n_largo, n_tendencia, ratio_entrada, ratio_salida):
    ind = indicators(df, n_corto, n_largo, n_tendencia, ratio_entrada, ratio_salida)

    compresion = ind["ratio_vol"] < ratio_entrada
    en_tendencia_alcista = df["close"] > ind["ma_tendencia"]

    entries = (compresion & en_tendencia_alcista).fillna(False)

    expansion = ind["tr"] > ind["umbral_salida"]
    exits = expansion.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits