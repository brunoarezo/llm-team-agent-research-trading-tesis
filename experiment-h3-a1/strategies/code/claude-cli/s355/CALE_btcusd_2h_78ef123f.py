import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "dia_salida": (0, 4, "int"),
    "ma_periodo": (100, 300, "int"),
}


def indicators(df, dia_entrada, dia_salida, ma_periodo):
    close = df["close"]
    ma = close.rolling(window=ma_periodo, min_periods=ma_periodo).mean()

    dow = df.index.dayofweek
    dow_prev = pd.Series(dow, index=df.index).shift(1)

    es_primera_barra_dia_entrada = (dow == dia_entrada) & (dow_prev != dia_entrada)
    es_primera_barra_dia_salida = (dow == dia_salida) & (dow_prev != dia_salida)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["dow"] = dow
    out["primera_barra_entrada"] = es_primera_barra_dia_entrada.fillna(False)
    out["primera_barra_salida"] = es_primera_barra_dia_salida.fillna(False)
    return out


def generate_signals(df, dia_entrada, dia_salida, ma_periodo):
    ind = indicators(df, dia_entrada, dia_salida, ma_periodo)
    close = df["close"]

    filtro_regimen = close > ind["ma"]

    entries = ind["primera_barra_entrada"] & filtro_regimen
    exits = ind["primera_barra_salida"]

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits