import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (30, 90, "int"),
    "comp_corta": (5, 20, "int"),
    "comp_larga": (25, 70, "int"),
    "salida_ema": (5, 30, "int"),
    "salida_canal_m": (5, 30, "int"),
}


def indicators(df, canal_n, comp_corta, comp_larga, salida_ema, salida_canal_m):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    canal_superior = high.shift(1).rolling(canal_n).max()

    rango = high - low
    rango_corto = rango.rolling(comp_corta).mean()
    rango_largo = rango.shift(comp_corta).rolling(comp_larga).mean()

    ema_salida = close.ewm(span=salida_ema, adjust=False).mean()
    canal_inferior_salida = low.shift(1).rolling(salida_canal_m).min()

    out = pd.DataFrame(index=df.index)
    out["canal_superior"] = canal_superior
    out["rango_corto"] = rango_corto
    out["rango_largo"] = rango_largo
    out["ema_salida"] = ema_salida
    out["canal_inferior_salida"] = canal_inferior_salida
    return out


def generate_signals(df, canal_n, comp_corta, comp_larga, salida_ema, salida_canal_m):
    ind = indicators(df, canal_n, comp_corta, comp_larga, salida_ema, salida_canal_m)
    close = df["close"]
    low = df["low"]

    ruptura = close > ind["canal_superior"]
    compresion = ind["rango_corto"] < ind["rango_largo"]

    entries = (ruptura & compresion).fillna(False)

    salida_media = close < ind["ema_salida"]
    salida_canal = low <= ind["canal_inferior_salida"]

    exits = (salida_media | salida_canal).fillna(False)

    return entries, exits