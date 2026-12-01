import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_len": (10, 60, "int"),
    "atr_len": (7, 40, "int"),
    "k_banda": (0.5, 3.0, "float"),
    "pend_len": (3, 30, "int"),
}


def indicators(df, ema_len, atr_len, k_banda, pend_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ema = close.ewm(span=ema_len, adjust=False, min_periods=ema_len).mean()

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    banda_sup = ema + k_banda * atr
    ema_pend = ema - ema.shift(pend_len)

    out = pd.DataFrame(index=df.index)
    out["ema"] = ema
    out["atr"] = atr
    out["banda_sup"] = banda_sup
    out["ema_pend"] = ema_pend
    return out


def generate_signals(df, ema_len, atr_len, k_banda, pend_len):
    ind = indicators(df, ema_len, atr_len, k_banda, pend_len)
    close = df["close"]

    banda_sup = ind["banda_sup"]
    ema = ind["ema"]
    ema_pend = ind["ema_pend"]

    sobre_banda = close > banda_sup
    sobre_banda_prev = sobre_banda.shift(1).fillna(False).astype(bool)

    primer_cruce = sobre_banda & (~sobre_banda_prev)
    ema_subiendo = ema_pend > 0

    entries = primer_cruce & ema_subiendo & banda_sup.notna() & ema_pend.notna()
    entries = entries.fillna(False)

    exits = (close < ema).fillna(False)

    return entries, exits