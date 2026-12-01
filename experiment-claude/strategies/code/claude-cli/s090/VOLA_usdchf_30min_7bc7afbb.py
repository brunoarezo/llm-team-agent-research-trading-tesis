import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (10, 40, "int"),
    "k_rango": (1.3, 3.0, "float"),
    "sma_n": (20, 100, "int"),
    "hold_max": (4, 24, "int"),
}


def indicators(df, atr_n, k_rango, sma_n, hold_max):
    rango = df["high"] - df["low"]
    rango_medio = rango.rolling(atr_n).mean().shift(1)
    rango_rel = rango / rango_medio

    pos_en_barra = (df["close"] - df["low"]) / rango.replace(0, np.nan)

    sma = df["close"].rolling(sma_n).mean()

    mediana_barra = (df["high"] + df["low"]) / 2.0

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_medio"] = rango_medio
    out["rango_rel"] = rango_rel
    out["pos_en_barra"] = pos_en_barra
    out["sma"] = sma
    out["mediana_barra"] = mediana_barra
    return out


def generate_signals(df, atr_n, k_rango, sma_n, hold_max):
    ind = indicators(df, atr_n, k_rango, sma_n, hold_max)

    barra_panico = (
        (ind["rango_rel"] > k_rango)
        & (ind["pos_en_barra"] <= (1.0 / 3.0))
        & (df["close"] < ind["sma"])
    )
    barra_panico = barra_panico.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    close = df["close"].values
    mediana = ind["mediana_barra"].values
    panico = barra_panico.values

    en_posicion = False
    barras_en_pos = 0
    objetivo_salida = np.nan

    for i in range(n):
        if not en_posicion:
            if panico[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_pos = 0
                objetivo_salida = mediana[i]
        else:
            barras_en_pos += 1
            salir = (close[i] >= objetivo_salida) or (barras_en_pos >= hold_max)
            if salir:
                exits.iloc[i] = True
                en_posicion = False
                objetivo_salida = np.nan

    return entries, exits