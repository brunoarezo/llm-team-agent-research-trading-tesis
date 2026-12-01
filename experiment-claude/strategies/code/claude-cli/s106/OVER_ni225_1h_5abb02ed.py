import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (13, 16, "int"),
    "hora_apertura": (7, 10, "int"),
    "periodo_media": (5, 30, "int"),
    "usar_filtro_regimen": (0, 1, "int"),
}


def indicators(df, hora_cierre, hora_apertura, periodo_media, usar_filtro_regimen):
    close = df["close"]
    media = close.rolling(window=periodo_media, min_periods=periodo_media).mean()
    hora = df.index.hour

    es_barra_cierre = pd.Series(hora == hora_cierre, index=df.index)
    es_barra_apertura = pd.Series(hora == hora_apertura, index=df.index)

    regimen_alcista = close > media

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["media"] = media
    out["hora"] = hora
    out["es_barra_cierre"] = es_barra_cierre.astype(float)
    out["es_barra_apertura"] = es_barra_apertura.astype(float)
    out["regimen_alcista"] = regimen_alcista.astype(float)
    return out


def generate_signals(df, hora_cierre, hora_apertura, periodo_media, usar_filtro_regimen):
    ind = indicators(df, hora_cierre, hora_apertura, periodo_media, usar_filtro_regimen)

    entradas = ind["es_barra_cierre"] == 1.0
    salidas = ind["es_barra_apertura"] == 1.0

    if usar_filtro_regimen == 1:
        entradas = entradas & (ind["regimen_alcista"] == 1.0)

    entradas = entradas.fillna(False).astype(bool)
    salidas = salidas.fillna(False).astype(bool)

    return entradas, salidas