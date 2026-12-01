import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "ventana_q": (40, 300, "int"),
    "cuantil_atr": (0.1, 0.6, "float"),
    "canal": (10, 50, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, atr_len, ventana_q, cuantil_atr, canal):
    tr = _true_range(df)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    q_low = atr.rolling(window=ventana_q, min_periods=ventana_q).quantile(cuantil_atr)
    q_high = atr.rolling(window=ventana_q, min_periods=ventana_q).quantile(0.75)

    canal_max_prev = df["close"].rolling(window=canal, min_periods=canal).max().shift(1)
    canal_high = df["high"].rolling(window=canal, min_periods=canal).max()
    canal_low = df["low"].rolling(window=canal, min_periods=canal).min()
    canal_mid = (canal_high + canal_low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["q_low"] = q_low
    out["q_high"] = q_high
    out["canal_max_prev"] = canal_max_prev
    out["canal_mid"] = canal_mid
    out["compresion"] = atr < q_low
    out["ruptura"] = df["close"] > canal_max_prev
    return out


def generate_signals(df, atr_len, ventana_q, cuantil_atr, canal):
    ind = indicators(df, atr_len, ventana_q, cuantil_atr, canal)

    entries = (ind["compresion"] & ind["ruptura"]).fillna(False)

    exit_mid = df["close"] < ind["canal_mid"]
    exit_expansion = ind["atr"] > ind["q_high"]
    exits = (exit_mid | exit_expansion).fillna(False)

    return entries, exits