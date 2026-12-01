import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (7, 13, "int"),
    "hora_salida": (13, 20, "int"),
    "dia_objetivo": (1, 4, "int"),
    "ultimas_n": (3, 12, "int"),
    "hold_max": (2, 10, "int"),
}


def indicators(df, hora_entrada, hora_salida, dia_objetivo, ultimas_n, hold_max):
    close = df["close"]
    ret_1b = close.pct_change()
    ret_acum = ret_1b.rolling(ultimas_n).sum()

    hora = df.index.hour
    dow = df.index.dayofweek

    es_hora_entrada = pd.Series(hora == hora_entrada, index=df.index)
    es_hora_salida = pd.Series(hora == hora_salida, index=df.index)
    es_dia_objetivo = pd.Series(dow == dia_objetivo, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_acum_previo"] = ret_acum
    out["es_hora_entrada"] = es_hora_entrada.astype(float)
    out["es_hora_salida"] = es_hora_salida.astype(float)
    out["es_dia_objetivo"] = es_dia_objetivo.astype(float)
    return out


def generate_signals(df, hora_entrada, hora_salida, dia_objetivo, ultimas_n, hold_max):
    close = df["close"]
    ret_1b = close.pct_change()
    ret_acum = ret_1b.rolling(ultimas_n).sum()

    hora = df.index.hour
    dow = df.index.dayofweek

    es_hora_entrada = (hora == hora_entrada)
    es_hora_salida = (hora == hora_salida)
    es_dia_objetivo = (dow == dia_objetivo)

    condicion_dia_hora = es_dia_objetivo & es_hora_entrada
    condicion_retorno = ret_acum < 0

    entries = pd.Series(condicion_dia_hora & condicion_retorno.values, index=df.index)
    entries = entries.fillna(False)

    condicion_salida_hora = es_dia_objetivo & es_hora_salida
    exits_hora = pd.Series(condicion_salida_hora, index=df.index)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.values
    exits_hora_arr = exits_hora.values
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if exits_hora_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        if entries_arr[i] and not en_posicion:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits