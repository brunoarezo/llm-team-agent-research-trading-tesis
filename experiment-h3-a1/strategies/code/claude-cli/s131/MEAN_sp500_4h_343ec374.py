import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_larga": (80, 300, "int"),
    "n_corta": (10, 40, "int"),
    "n_rsi": (5, 25, "int"),
    "umbral_rsi": (25.0, 55.0, "float"),
    "max_barras": (3, 20, "int"),
}


def _rsi(close, n_rsi):
    delta = close.diff()
    ganancia = delta.clip(lower=0.0)
    perdida = -delta.clip(upper=0.0)
    media_ganancia = ganancia.ewm(alpha=1.0 / n_rsi, min_periods=n_rsi, adjust=False).mean()
    media_perdida = perdida.ewm(alpha=1.0 / n_rsi, min_periods=n_rsi, adjust=False).mean()
    rs = media_ganancia / media_perdida.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(media_perdida != 0.0, 100.0)
    return rsi


def indicators(df, n_larga, n_corta, n_rsi, umbral_rsi, max_barras):
    close = df["close"]

    sma_larga = close.rolling(window=n_larga, min_periods=n_larga).mean()
    sma_corta = close.rolling(window=n_corta, min_periods=n_corta).mean()
    rsi = _rsi(close, n_rsi)

    salida = pd.DataFrame(index=df.index)
    salida["sma_larga"] = sma_larga
    salida["sma_corta"] = sma_corta
    salida["rsi"] = rsi
    salida["tendencia_alcista"] = close > sma_larga
    salida["retroceso"] = close < sma_corta
    salida["rsi_bajo"] = rsi < umbral_rsi

    return salida


def generate_signals(df, n_larga, n_corta, n_rsi, umbral_rsi, max_barras):
    ind = indicators(df, n_larga, n_corta, n_rsi, umbral_rsi, max_barras)
    close = df["close"]

    condicion_entrada = (
        ind["tendencia_alcista"]
        & ind["retroceso"]
        & ind["rsi_bajo"]
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if not en_posicion:
            if i > 0 and condicion_entrada.iloc[i - 1]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            sma_corta_actual = ind["sma_corta"].iloc[i]
            condicion_salida = (
                pd.notna(sma_corta_actual) and close.iloc[i] > sma_corta_actual
            ) or (barras_en_posicion >= max_barras)

            if condicion_salida:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits