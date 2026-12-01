import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (15, 20, "int"),
    "hora_salida": (0, 6, "int"),
    "trend_n": (50, 300, "int"),
    "ret_n": (12, 48, "int"),
    "caida_max": (0.02, 0.10, "float"),
}


def indicators(df, hora_cierre, hora_salida, trend_n, ret_n, caida_max):
    close = df["close"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    ret_sesion = close / close.shift(ret_n) - 1.0

    hora = df.index.hour
    es_barra_cierre = pd.Series(hora == hora_cierre, index=df.index)
    es_barra_salida = pd.Series(hora == hora_salida, index=df.index)

    tendencia_alcista = close > sma_trend
    no_desplome = ret_sesion > -caida_max

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["ret_sesion"] = ret_sesion
    out["tendencia_alcista"] = tendencia_alcista.astype(float)
    out["no_desplome"] = no_desplome.astype(float)
    out["es_barra_cierre"] = es_barra_cierre.astype(float)
    out["es_barra_salida"] = es_barra_salida.astype(float)
    return out


def generate_signals(df, hora_cierre, hora_salida, trend_n, ret_n, caida_max):
    close = df["close"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    ret_sesion = close / close.shift(ret_n) - 1.0

    hora = df.index.hour
    es_barra_cierre = hora == hora_cierre
    es_barra_salida = hora == hora_salida

    tendencia_alcista = close > sma_trend
    no_desplome = ret_sesion > -caida_max

    entries = pd.Series(es_barra_cierre & tendencia_alcista.values & no_desplome.values, index=df.index)
    exits = pd.Series(es_barra_salida, index=df.index)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits