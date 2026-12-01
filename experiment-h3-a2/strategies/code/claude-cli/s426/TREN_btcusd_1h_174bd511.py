import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vwap_ventana": (30, 250, "int"),
    "banda_pct": (0.001, 0.02, "float"),
    "pendiente_barras": (5, 60, "int"),
    "confirm_barras": (3, 40, "int"),
}


def indicators(df, vwap_ventana, banda_pct, pendiente_barras, confirm_barras):
    close = df["close"]
    volume = df["volume"]

    pv = close * volume
    sum_pv = pv.rolling(window=vwap_ventana, min_periods=vwap_ventana).sum()
    sum_v = volume.rolling(window=vwap_ventana, min_periods=vwap_ventana).sum()
    vwap = sum_pv / sum_v

    vwap_prev = vwap.shift(pendiente_barras)
    vwap_pendiente = vwap - vwap_prev

    close_prev = close.shift(confirm_barras)
    close_momentum = close - close_prev

    banda_sup = vwap * (1.0 + banda_pct)
    banda_inf = vwap * (1.0 - banda_pct)

    dist_vwap_pct = (close - vwap) / vwap

    out = pd.DataFrame(index=df.index)
    out["vwap"] = vwap
    out["vwap_pendiente"] = vwap_pendiente
    out["close_momentum"] = close_momentum
    out["banda_sup"] = banda_sup
    out["banda_inf"] = banda_inf
    out["dist_vwap_pct"] = dist_vwap_pct
    return out


def generate_signals(df, vwap_ventana, banda_pct, pendiente_barras, confirm_barras):
    ind = indicators(df, vwap_ventana, banda_pct, pendiente_barras, confirm_barras)
    close = df["close"]

    vwap = ind["vwap"]
    vwap_pendiente = ind["vwap_pendiente"]
    close_momentum = ind["close_momentum"]
    banda_sup = ind["banda_sup"]
    banda_inf = ind["banda_inf"]

    valid = vwap.notna() & vwap_pendiente.notna() & close_momentum.notna()

    entries = (
        valid
        & (close > banda_sup)
        & (vwap_pendiente > 0)
        & (close_momentum > 0)
    )

    exits = (
        valid
        & ((close < banda_inf) | (vwap_pendiente <= 0))
    )

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits