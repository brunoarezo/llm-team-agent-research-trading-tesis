import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_ruptura": (10, 100, "int"),
    "ventana_rapida": (10, 60, "int"),
    "ventana_lenta": (70, 250, "int"),
    "barras_trailing": (5, 40, "int"),
}


def indicators(df, ventana_ruptura, ventana_rapida, ventana_lenta, barras_trailing):
    close = df["close"]

    max_ruptura = close.rolling(ventana_ruptura).max()
    sma_rapida = close.rolling(ventana_rapida).mean()
    sma_lenta = close.rolling(ventana_lenta).mean()
    min_trailing = close.rolling(barras_trailing).min()

    out = pd.DataFrame(index=df.index)
    out["max_ruptura"] = max_ruptura
    out["sma_rapida"] = sma_rapida
    out["sma_lenta"] = sma_lenta
    out["min_trailing"] = min_trailing
    out["dist_ruptura"] = close - max_ruptura
    out["dist_trailing"] = close - min_trailing
    out["separacion_medias"] = sma_rapida - sma_lenta
    return out


def generate_signals(df, ventana_ruptura, ventana_rapida, ventana_lenta, barras_trailing):
    close = df["close"]

    ind = indicators(df, ventana_ruptura, ventana_rapida, ventana_lenta, barras_trailing)

    # Máximo previo a la barra actual (excluye la barra en curso para evitar look-ahead)
    max_previo = close.shift(1).rolling(ventana_ruptura).max()
    ruptura_alcista = close > max_previo

    tendencia_confirmada = ind["sma_rapida"] > ind["sma_lenta"]

    entries = (ruptura_alcista & tendencia_confirmada).fillna(False)

    # Mínimo trailing previo a la barra actual
    min_previo = close.shift(1).rolling(barras_trailing).min()
    exits = (close < min_previo).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits