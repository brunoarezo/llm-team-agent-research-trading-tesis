import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_donchian": (20, 40, "int"),
    "ma_tendencia": (30, 120, "int"),
    "pendiente_n": (5, 20, "int"),
    "n_salida": (5, 20, "int"),
}


def indicators(df, n_donchian, ma_tendencia, pendiente_n, n_salida):
    close = df["close"]

    # Canal de Donchian de entrada sobre cierres, excluyendo la barra actual
    donchian_max_entrada = close.shift(1).rolling(window=n_donchian, min_periods=n_donchian).max()

    # Canal de Donchian de salida (mas corto), excluyendo la barra actual
    donchian_min_salida = close.shift(1).rolling(window=n_salida, min_periods=n_salida).min()

    # Media movil de tendencia lenta
    ma_lenta = close.rolling(window=ma_tendencia, min_periods=ma_tendencia).mean()

    # Pendiente de la media: diferencia respecto a pendiente_n barras atras
    pendiente_ma = ma_lenta - ma_lenta.shift(pendiente_n)

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["donchian_max_entrada"] = donchian_max_entrada
    out["donchian_min_salida"] = donchian_min_salida
    out["ma_lenta"] = ma_lenta
    out["pendiente_ma"] = pendiente_ma

    return out


def generate_signals(df, n_donchian, ma_tendencia, pendiente_n, n_salida):
    ind = indicators(df, n_donchian, ma_tendencia, pendiente_n, n_salida)

    close = ind["close"]
    donchian_max_entrada = ind["donchian_max_entrada"]
    donchian_min_salida = ind["donchian_min_salida"]
    ma_lenta = ind["ma_lenta"]
    pendiente_ma = ind["pendiente_ma"]

    ruptura_alcista = close > donchian_max_entrada
    por_encima_de_ma = close > ma_lenta
    tendencia_alcista = pendiente_ma > 0

    entries = ruptura_alcista & por_encima_de_ma & tendencia_alcista
    entries = entries.fillna(False)

    ruptura_bajista_salida = close < donchian_min_salida
    bajo_ma = close < ma_lenta

    exits = ruptura_bajista_salida | bajo_ma
    exits = exits.fillna(False)

    return entries, exits