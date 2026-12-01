import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tend": (50, 250, "int"),
    "n_canal": (10, 40, "int"),
    "pct_bajo": (5.0, 35.0, "float"),
}


def indicators(df, n_tend, n_canal, pct_bajo):
    close = df["close"]

    sma_tend = close.rolling(window=n_tend, min_periods=n_tend).mean()

    roll_close = close.rolling(window=n_canal, min_periods=n_canal)
    banda_inferior = roll_close.quantile(pct_bajo / 100.0)
    mediana_canal = roll_close.median()

    return pd.DataFrame(
        {
            "sma_tend": sma_tend,
            "banda_inferior": banda_inferior,
            "mediana_canal": mediana_canal,
        },
        index=df.index,
    )


def generate_signals(df, n_tend, n_canal, pct_bajo):
    ind = indicators(df, n_tend, n_canal, pct_bajo)
    close = df["close"]

    tendencia_alcista = close > ind["sma_tend"]
    retroceso_profundo = close < ind["banda_inferior"]

    entries = (retroceso_profundo & tendencia_alcista).fillna(False)

    recupero_centro = close > ind["mediana_canal"]
    invalida_tendencia = close < ind["sma_tend"]

    exits = (recupero_centro | invalida_tendencia).fillna(False)

    return entries, exits