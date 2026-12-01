import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ruptura": (20, 60, "int"),
    "n_salida": (5, 25, "int"),
    "n_filtro": (30, 120, "int"),
    "umbral_tercio": (0.5, 0.85, "float"),
}


def indicators(df, n_ruptura, n_salida, n_filtro, umbral_tercio):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Máximo estructural de las n_ruptura barras previas (excluida la actual)
    max_ruptura = high.rolling(n_ruptura).max().shift(1)

    # Mínimo estructural de las n_salida barras previas (excluida la actual)
    min_salida = low.rolling(n_salida).min().shift(1)

    # Posición del cierre dentro del rango de la barra actual
    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    # Filtro de tendencia mayor
    sma_filtro = close.rolling(n_filtro).mean()

    out = pd.DataFrame(index=df.index)
    out["max_ruptura"] = max_ruptura
    out["min_salida"] = min_salida
    out["pos_en_rango"] = pos_en_rango
    out["sma_filtro"] = sma_filtro
    out["dist_sobre_ruptura"] = close - max_ruptura
    out["dist_bajo_salida"] = close - min_salida
    return out


def generate_signals(df, n_ruptura, n_salida, n_filtro, umbral_tercio):
    ind = indicators(df, n_ruptura, n_salida, n_filtro, umbral_tercio)
    close = df["close"]

    ruptura_alcista = close > ind["max_ruptura"]
    cierre_tercio_alto = ind["pos_en_rango"] > umbral_tercio
    sobre_filtro = close > ind["sma_filtro"]

    entries = ruptura_alcista & cierre_tercio_alto & sobre_filtro
    entries = entries.fillna(False)

    ruptura_bajista = close < ind["min_salida"]
    bajo_filtro = close < ind["sma_filtro"]

    exits = ruptura_bajista | bajo_filtro
    exits = exits.fillna(False)

    return entries, exits