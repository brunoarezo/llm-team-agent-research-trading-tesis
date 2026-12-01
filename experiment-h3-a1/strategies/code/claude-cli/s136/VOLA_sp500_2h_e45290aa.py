import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "rank_n": (30, 150, "int"),
    "comp_pct": (10.0, 40.0, "float"),
    "comp_bars": (2, 15, "int"),
    "trend_n": (20, 120, "int"),
}


def indicators(df, atr_n, rank_n, comp_pct, comp_bars, trend_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = (high - low).astype(float)
    atr = rango.rolling(atr_n).mean()

    umbral_comp = atr.rolling(rank_n).quantile(comp_pct / 100.0)
    es_compresion = (atr < umbral_comp).astype(float)
    compresion_sostenida = es_compresion.rolling(comp_bars).sum()

    media_atr_rank = atr.rolling(rank_n).mean()
    media_precio_trend = close.rolling(trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["umbral_comp"] = umbral_comp
    out["compresion_sostenida_count"] = compresion_sostenida
    out["media_atr_rank"] = media_atr_rank
    out["media_precio_trend"] = media_precio_trend
    return out


def generate_signals(df, atr_n, rank_n, comp_pct, comp_bars, trend_n):
    ind = indicators(df, atr_n, rank_n, comp_pct, comp_bars, trend_n)
    close = df["close"]

    compresion_confirmada = ind["compresion_sostenida_count"] >= comp_bars
    tendencia_alcista = close > ind["media_precio_trend"]

    entradas = (compresion_confirmada & tendencia_alcista).fillna(False)

    expansion = ind["atr"] > ind["media_atr_rank"]
    salidas = expansion.fillna(False)

    entradas = entradas.astype(bool)
    salidas = salidas.astype(bool)

    return entradas, salidas