import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "hold_bars": (12, 36, "int"),
    "ultimas_n": (3, 12, "int"),
    "umbral_ret": (0.5, 5.0, "float"),
}


def indicators(df, hora_entrada, hold_bars, ultimas_n, umbral_ret):
    # Retorno acumulado (%) de las ultimas_n barras hasta la barra actual (cerrada),
    # sin usar información futura.
    ret_acum = df["close"].pct_change(periods=ultimas_n) * 100.0

    dayofweek = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    hour = pd.Series(df.index.hour, index=df.index).astype(float)

    es_martes = (dayofweek == 1.0).astype(float)
    es_hora_entrada = (hour == float(hora_entrada)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["ret_acum_pct"] = ret_acum
    out["dayofweek"] = dayofweek
    out["hour"] = hour
    out["es_martes"] = es_martes
    out["es_hora_entrada"] = es_hora_entrada
    return out


def generate_signals(df, hora_entrada, hold_bars, ultimas_n, umbral_ret):
    ret_acum = df["close"].pct_change(periods=ultimas_n) * 100.0

    dayofweek = df.index.dayofweek
    hour = df.index.hour

    es_martes = pd.Series(dayofweek == 1, index=df.index)
    es_hora_entrada = pd.Series(hour == hora_entrada, index=df.index)

    # Filtro de amplitud: no comprar si el crudo ya viene disparado
    # (retorno acumulado previo por encima del umbral).
    filtro_amplitud = (ret_acum <= umbral_ret).fillna(False)

    entries = es_martes & es_hora_entrada & filtro_amplitud
    entries = entries.fillna(False).astype(bool)

    # Salida estrictamente por calendario: hold_bars barras después de la entrada,
    # sin adelantar información (shift positivo, solo usa el pasado).
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits