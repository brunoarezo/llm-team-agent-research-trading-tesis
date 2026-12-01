import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pers_n": (5, 30, "int"),
    "pers_umbral": (0.55, 0.85, "float"),
    "tend_n": (10, 100, "int"),
    "vol_rapido": (3, 15, "int"),
    "vol_lento": (20, 80, "int"),
}


def indicators(df, pers_n, pers_umbral, tend_n, vol_rapido, vol_lento):
    close = df["close"]
    volume = df["volume"]

    alza = (close > close.shift(1)).astype(float)
    persistencia = alza.rolling(pers_n).mean()

    media_tend = close.rolling(tend_n).mean()

    vol_medio_rapido = volume.rolling(vol_rapido).mean()
    vol_medio_lento = volume.rolling(vol_lento).mean()
    participacion = vol_medio_rapido - vol_medio_lento

    out = pd.DataFrame(index=df.index)
    out["persistencia"] = persistencia
    out["media_tend"] = media_tend
    out["vol_medio_rapido"] = vol_medio_rapido
    out["vol_medio_lento"] = vol_medio_lento
    out["participacion"] = participacion
    return out


def generate_signals(df, pers_n, pers_umbral, tend_n, vol_rapido, vol_lento):
    close = df["close"]
    ind = indicators(df, pers_n, pers_umbral, tend_n, vol_rapido, vol_lento)

    persistencia = ind["persistencia"]
    media_tend = ind["media_tend"]
    participacion_ok = ind["vol_medio_rapido"] > ind["vol_medio_lento"]

    tendencia_alcista = close > media_tend

    entries = (persistencia > pers_umbral) & tendencia_alcista & participacion_ok
    exits = (persistencia < 0.5) | (close < media_tend)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits