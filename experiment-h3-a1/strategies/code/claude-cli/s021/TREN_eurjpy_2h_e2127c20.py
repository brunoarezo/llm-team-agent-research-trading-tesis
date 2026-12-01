import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (40, 220, "int"),
    "n_salida": (10, 80, "int"),
    "n_filtro": (10, 60, "int"),
}


def indicators(df, n_entrada, n_salida, n_filtro):
    close = df["close"]

    # Canal Donchian superior: máximo de las n_entrada barras ANTERIORES
    # (rolling max incluye la barra actual, por eso se desplaza 1 para
    # que en la barra t solo se vean datos hasta t-1).
    donchian_upper = close.rolling(n_entrada, min_periods=n_entrada).max().shift(1)

    # Canal Donchian inferior para la salida, mismo criterio anti-lookahead.
    donchian_lower = close.rolling(n_salida, min_periods=n_salida).min().shift(1)

    # Filtro de deriva estructural: pendiente de la media móvil de n_filtro
    # barras, medida contra su propio valor de hace n_filtro barras. No es
    # solo el nivel de la SMA (que casi nunca frena una ruptura de máximos),
    # sino su inclinación: exige que la media esté efectivamente subiendo.
    sma_filtro = close.rolling(n_filtro, min_periods=n_filtro).mean()
    filtro_pendiente = sma_filtro - sma_filtro.shift(n_filtro)

    out = pd.DataFrame(index=df.index)
    out["donchian_upper"] = donchian_upper
    out["donchian_lower"] = donchian_lower
    out["sma_filtro"] = sma_filtro
    out["filtro_pendiente"] = filtro_pendiente
    return out


def generate_signals(df, n_entrada, n_salida, n_filtro):
    ind = indicators(df, n_entrada, n_salida, n_filtro)
    close = df["close"]

    entries = (close > ind["donchian_upper"]) & (ind["filtro_pendiente"] > 0)
    exits = close < ind["donchian_lower"]

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits