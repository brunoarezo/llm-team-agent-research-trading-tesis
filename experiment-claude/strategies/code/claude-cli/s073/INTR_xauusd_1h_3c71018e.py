import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_barras": (2, 12, "int"),
    "n_tendencia": (10, 80, "float"),
    "hora_entrada": (16, 22, "int"),
    "hora_salida": (7, 13, "int"),
}


def indicators(df, n_barras, n_tendencia, hora_entrada, hora_salida):
    close = df["close"]
    n_tendencia_i = int(round(n_tendencia))

    ret_reciente = close.pct_change(n_barras)
    sma_tendencia = close.rolling(n_tendencia_i).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_reciente"] = ret_reciente
    out["sma_tendencia"] = sma_tendencia
    out["close_vs_sma"] = close - sma_tendencia
    out["dow"] = dow
    out["hora"] = hora
    return out


def generate_signals(df, n_barras, n_tendencia, hora_entrada, hora_salida):
    close = df["close"]
    n_tendencia_i = int(round(n_tendencia))

    ret_reciente = close.pct_change(n_barras)
    sma_tendencia = close.rolling(n_tendencia_i).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hora = pd.Series(df.index.hour, index=df.index)

    es_viernes_entrada = (dow == 4) & (hora == hora_entrada)
    venta_descarga = ret_reciente < 0
    tendencia_alcista = close > sma_tendencia

    entries = es_viernes_entrada & venta_descarga & tendencia_alcista
    entries = entries.fillna(False)

    es_lunes_salida = (dow == 0) & (hora == hora_salida)
    exits = es_lunes_salida.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits