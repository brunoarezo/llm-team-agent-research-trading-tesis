import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (60, 160, "int"),
    "n_salida": (15, 60, "int"),
    "n_conf": (30, 120, "int"),
}


def indicators(df, n_canal, n_salida, n_conf):
    prev_close = df["close"].shift(1)
    prev_high = df["high"].shift(1)
    prev_low = df["low"].shift(1)

    canal_superior = prev_high.rolling(window=n_canal, min_periods=n_canal).max()
    canal_inferior = prev_low.rolling(window=n_salida, min_periods=n_salida).min()

    sma_conf = df["close"].rolling(window=n_conf, min_periods=n_conf).mean()
    sma_conf_pasada = sma_conf.shift(n_conf)
    pendiente_positiva = sma_conf > sma_conf_pasada

    out = pd.DataFrame(index=df.index)
    out["canal_superior"] = canal_superior
    out["canal_inferior"] = canal_inferior
    out["sma_conf"] = sma_conf
    out["sma_conf_pasada"] = sma_conf_pasada
    out["pendiente_positiva"] = pendiente_positiva
    out["close"] = df["close"]
    return out


def generate_signals(df, n_canal, n_salida, n_conf):
    ind = indicators(df, n_canal, n_salida, n_conf)

    ruptura_alcista = df["close"] > ind["canal_superior"]
    entries = (ruptura_alcista & ind["pendiente_positiva"]).fillna(False)

    ruptura_bajista = df["close"] < ind["canal_inferior"]
    caida_bajo_media = df["close"] < ind["sma_conf"]
    exits = (ruptura_bajista | caida_bajo_media).fillna(False)

    return entries, exits