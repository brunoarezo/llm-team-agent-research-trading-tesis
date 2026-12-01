import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_conteo": (30, 90, "int"),
    "umbral_entrada": (25, 45, "int"),
    "umbral_salida": (20, 40, "int"),
    "periodo_sma": (60, 200, "int"),
}


def indicators(df, ventana_conteo, umbral_entrada, umbral_salida, periodo_sma):
    up_bar = (df["close"] > df["open"]).astype(int)
    conteo_alcista = up_bar.rolling(window=ventana_conteo, min_periods=ventana_conteo).sum()
    sma = df["close"].rolling(window=periodo_sma, min_periods=periodo_sma).mean()

    out = pd.DataFrame(index=df.index)
    out["conteo_alcista"] = conteo_alcista
    out["sma"] = sma
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    return out


def generate_signals(df, ventana_conteo, umbral_entrada, umbral_salida, periodo_sma):
    ind = indicators(df, ventana_conteo, umbral_entrada, umbral_salida, periodo_sma)
    conteo = ind["conteo_alcista"]
    sma = ind["sma"]
    close = df["close"]

    cruce_alza = (conteo >= umbral_entrada) & (conteo.shift(1) < umbral_entrada)
    condicion_entrada = cruce_alza & (close > sma)

    condicion_salida = (conteo < umbral_salida) | (close < sma)

    valid = conteo.notna() & sma.notna()

    entries = condicion_entrada & valid
    exits = condicion_salida & valid

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits