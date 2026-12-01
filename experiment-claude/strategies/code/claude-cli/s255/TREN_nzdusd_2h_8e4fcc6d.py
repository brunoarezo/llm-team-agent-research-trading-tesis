import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (10, 60, "int"),
    "pend_n": (3, 20, "int"),
    "pers_n": (5, 40, "int"),
    "pers_min": (0.45, 0.75, "float"),
}


def indicators(df, canal_n, pend_n, pers_n, pers_min):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    canal_n = int(canal_n)
    pend_n = int(pend_n)
    pers_n = int(pers_n)
    mitad_n = max(1, canal_n // 2)

    # Máximo y mínimo de canal usando solo barras PREVIAS (excluye la actual)
    canal_max = high.rolling(canal_n, min_periods=canal_n).max().shift(1)
    canal_min_mitad = low.rolling(mitad_n, min_periods=mitad_n).min().shift(1)

    # Media móvil del canal (sobre cierres) y su pendiente respecto a pend_n barras atrás
    media_canal = close.rolling(canal_n, min_periods=canal_n).mean()
    pendiente = media_canal - media_canal.shift(pend_n)

    # Proporción de cierres alcistas (close > close previo) en la ventana pers_n
    alcista = (close > close.shift(1)).astype(float)
    prop_alcista = alcista.rolling(pers_n, min_periods=pers_n).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_max"] = canal_max
    out["canal_min_mitad"] = canal_min_mitad
    out["media_canal"] = media_canal
    out["pendiente"] = pendiente
    out["prop_alcista"] = prop_alcista
    out["pers_min_umbral"] = pers_min
    return out


def generate_signals(df, canal_n, pend_n, pers_n, pers_min):
    ind = indicators(df, canal_n, pend_n, pers_n, pers_min)
    close = df["close"]

    ruptura_alcista = close > ind["canal_max"]
    pendiente_positiva = ind["pendiente"] > 0
    persistencia_ok = ind["prop_alcista"] > pers_min

    entries = ruptura_alcista & pendiente_positiva & persistencia_ok
    entries = entries.fillna(False)

    ruptura_bajista = close < ind["canal_min_mitad"]
    pendiente_negativa = ind["pendiente"] < 0

    exits = ruptura_bajista | pendiente_negativa
    exits = exits.fillna(False)

    return entries, exits