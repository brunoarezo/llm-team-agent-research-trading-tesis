import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "canal_entrada": (20, 150, "int"),
    "canal_salida": (5, 40, "int"),
    "compresion_lookback": (80, 500, "int"),
    "compresion_umbral": (0.1, 0.5, "float"),
    "margen_atr": (0.0, 1.0, "float"),
}


def indicators(df, canal_entrada, canal_salida, compresion_lookback, compresion_umbral, margen_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de entrada (Donchian), calculado EXCLUYENDO la barra actual
    canal_max_entrada = high.rolling(canal_entrada).max().shift(1)
    canal_min_entrada = low.rolling(canal_entrada).min().shift(1)
    ancho_canal = (canal_max_entrada - canal_min_entrada) / close

    # Percentil de la anchura del canal dentro de su propia ventana histórica,
    # usando solo información hasta la barra anterior (anchura ya shifteada)
    percentil_ancho = ancho_canal.rolling(compresion_lookback).apply(
        lambda s: pd.Series(s).rank(pct=True).iloc[-1] if s.notna().all() else np.nan,
        raw=False,
    )

    # ATR(14) clásico, usando solo datos hasta la barra actual (Wilder)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    # Empuje de la ruptura por encima del canal, medido en múltiplos de ATR
    empuje_atr = (close - canal_max_entrada) / atr14

    # Canal de salida (más corto), excluyendo la barra actual
    canal_min_salida = low.rolling(canal_salida).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["canal_max_entrada"] = canal_max_entrada
    out["canal_min_entrada"] = canal_min_entrada
    out["ancho_canal"] = ancho_canal
    out["percentil_ancho"] = percentil_ancho
    out["atr14"] = atr14
    out["empuje_atr"] = empuje_atr
    out["canal_min_salida"] = canal_min_salida
    return out


def generate_signals(df, canal_entrada, canal_salida, compresion_lookback, compresion_umbral, margen_atr):
    ind = indicators(df, canal_entrada, canal_salida, compresion_lookback, compresion_umbral, margen_atr)
    close = df["close"]

    ruptura = close > ind["canal_max_entrada"]
    comprimido = ind["percentil_ancho"] <= compresion_umbral
    empuje_suficiente = ind["empuje_atr"] >= margen_atr

    entries = (ruptura & comprimido & empuje_suficiente).fillna(False)

    exits = (close < ind["canal_min_salida"]).fillna(False)

    return entries, exits