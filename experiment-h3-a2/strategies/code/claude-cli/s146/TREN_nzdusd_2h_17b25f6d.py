import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_lenta": (20, 100, "int"),
    "ma_rapida": (5, 20, "int"),
    "salida_n": (5, 30, "int"),
}


def indicators(df, ma_lenta, ma_rapida, salida_n):
    close = df["close"]

    sma_lenta = close.rolling(window=ma_lenta, min_periods=ma_lenta).mean()
    sma_rapida = close.rolling(window=ma_rapida, min_periods=ma_rapida).mean()

    # Pendiente de la media lenta: valor actual vs valor de hace ma_lenta barras.
    sma_lenta_prev = sma_lenta.shift(ma_lenta)
    pendiente = sma_lenta - sma_lenta_prev

    # Máximo de las últimas salida_n barras CERRADAS previas a la actual
    # (se excluye la barra actual desplazando el rolling max un periodo).
    max_salida_prev = close.rolling(window=salida_n, min_periods=salida_n).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_lenta"] = sma_lenta
    out["sma_rapida"] = sma_rapida
    out["pendiente"] = pendiente
    out["max_salida_prev"] = max_salida_prev
    out["close"] = close
    return out


def generate_signals(df, ma_lenta, ma_rapida, salida_n):
    ind = indicators(df, ma_lenta, ma_rapida, salida_n)
    close = df["close"]

    pendiente_positiva = ind["pendiente"] > 0
    cierre_sobre_lenta = close > ind["sma_lenta"]
    retroceso_consumado = close < ind["sma_rapida"]
    giro_alcista = close > close.shift(1)

    entries = (
        pendiente_positiva
        & cierre_sobre_lenta
        & retroceso_consumado
        & giro_alcista
    ).fillna(False)

    recupera_maximo = close > ind["max_salida_prev"]
    invalida_tendencia = close < ind["sma_lenta"]

    exits = (recupera_maximo | invalida_tendencia).fillna(False)

    return entries, exits