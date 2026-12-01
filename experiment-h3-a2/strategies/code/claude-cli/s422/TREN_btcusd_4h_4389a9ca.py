import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_entrada": (20, 100, "int"),
    "canal_salida": (10, 40, "int"),
    "ma_filtro": (50, 250, "int"),
    "amplitud_min": (0.02, 0.15, "float"),
}


def indicators(df, canal_entrada, canal_salida, ma_filtro, amplitud_min):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Máximo de cierres anteriores (excluye barra actual) para entrada
    max_cierre_entrada = close.shift(1).rolling(canal_entrada).max()

    # Amplitud del canal de entrada calculada sobre ventana que termina en la barra previa
    high_prev = high.shift(1).rolling(canal_entrada).max()
    low_prev = low.shift(1).rolling(canal_entrada).min()
    amplitud_rel = (high_prev - low_prev) / close.shift(1)

    # Mínimo de cierres anteriores para salida por estructura
    min_cierre_salida = close.shift(1).rolling(canal_salida).min()

    # Media móvil de filtro de tendencia
    ma = close.rolling(ma_filtro).mean()

    out = pd.DataFrame(index=df.index)
    out["max_cierre_entrada"] = max_cierre_entrada
    out["amplitud_rel"] = amplitud_rel
    out["min_cierre_salida"] = min_cierre_salida
    out["ma_filtro"] = ma
    return out


def generate_signals(df, canal_entrada, canal_salida, ma_filtro, amplitud_min):
    ind = indicators(df, canal_entrada, canal_salida, ma_filtro, amplitud_min)
    close = df["close"]

    entries = (
        (close > ind["max_cierre_entrada"])
        & (ind["amplitud_rel"] >= amplitud_min)
        & (close > ind["ma_filtro"])
    )
    entries = entries.fillna(False)

    exits = (close < ind["min_cierre_salida"]) | (close < ind["ma_filtro"])
    exits = exits.fillna(False)

    return entries, exits