import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 60, "int"),
    "k_rango": (1.3, 3.0, "float"),
    "cuartil": (0.15, 0.4, "float"),
    "sma_largo": (50, 250, "int"),
    "sma_corto": (5, 30, "int"),
}


def indicators(df, n_rango, k_rango, cuartil, sma_largo, sma_corto):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    mediana_rango = rango.rolling(n_rango).median()
    ratio_rango = rango / mediana_rango

    umbral_cierre = low + cuartil * rango
    sma_largo_s = close.rolling(sma_largo).mean()
    sma_corto_s = close.rolling(sma_corto).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["mediana_rango"] = mediana_rango
    out["ratio_rango"] = ratio_rango
    out["umbral_cierre"] = umbral_cierre
    out["sma_largo"] = sma_largo_s
    out["sma_corto"] = sma_corto_s
    out["k_rango"] = k_rango
    return out


def generate_signals(df, n_rango, k_rango, cuartil, sma_largo, sma_corto):
    ind = indicators(df, n_rango, k_rango, cuartil, sma_largo, sma_corto)
    close = df["close"]

    capitulacion = ind["ratio_rango"] > k_rango
    cierre_bajo = close < ind["umbral_cierre"]
    tendencia_ok = close > ind["sma_largo"]

    entries = capitulacion & cierre_bajo & tendencia_ok
    entries = entries.fillna(False)

    exits = close > ind["sma_corto"]
    exits = exits.fillna(False)

    return entries, exits