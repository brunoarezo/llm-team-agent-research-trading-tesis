import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rv_corto": (6, 40, "int"),
    "rv_ventana": (150, 1200, "int"),
    "umbral_bajo": (0.15, 0.45, "float"),
    "umbral_alto": (0.55, 0.85, "float"),
    "tendencia_n": (15, 150, "int"),
}


def indicators(df, rv_corto, rv_ventana, umbral_bajo, umbral_alto, tendencia_n):
    close = df["close"]

    ret = close.pct_change()
    rv = ret.pow(2).rolling(rv_corto, min_periods=rv_corto).sum()

    rv_cuantil = rv.rolling(rv_ventana, min_periods=rv_corto).rank(pct=True)

    trend_ma = close.rolling(tendencia_n, min_periods=tendencia_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["rv"] = rv
    out["rv_cuantil"] = rv_cuantil
    out["trend_ma"] = trend_ma
    out["umbral_bajo"] = umbral_bajo
    out["umbral_alto"] = umbral_alto
    return out


def generate_signals(df, rv_corto, rv_ventana, umbral_bajo, umbral_alto, tendencia_n):
    ind = indicators(df, rv_corto, rv_ventana, umbral_bajo, umbral_alto, tendencia_n)

    close = df["close"]

    rv_cuantil_prev = ind["rv_cuantil"].shift(1)
    trend_ma_prev = ind["trend_ma"].shift(1)
    close_prev = close.shift(1)

    valid = rv_cuantil_prev.notna() & trend_ma_prev.notna() & close_prev.notna()

    entries = valid & (rv_cuantil_prev < umbral_bajo) & (close_prev > trend_ma_prev)
    exits = valid & ((rv_cuantil_prev > umbral_alto) | (close_prev < trend_ma_prev))

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits