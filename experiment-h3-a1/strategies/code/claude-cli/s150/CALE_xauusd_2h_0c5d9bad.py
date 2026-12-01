import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),      # 0=lunes ... 4=viernes (miercoles=2)
    "dia_salida": (0, 4, "int"),       # dia de cierre (viernes=4)
    "hora_ref": (0, 22, "int"),        # hora del dia (UTC) que define la barra de corte, en horas
    "periodo_filtro": (5, 60, "int"),  # periodo de la media simple de filtro de tendencia
    "max_barras": (4, 40, "int"),      # salida forzada por tiempo si falta el dia de salida
}


def _hora_coincide(index, hora_ref):
    # Una barra de 2h "coincide" con hora_ref si esa hora cae dentro del
    # intervalo [hora_barra, hora_barra+2). Esto ancla el disparo a una
    # franja horaria concreta sin depender de que exista exactamente esa hora.
    horas = index.hour
    return (horas <= hora_ref) & (hora_ref < horas + 2)


def indicators(df, dia_entrada, dia_salida, hora_ref, periodo_filtro, max_barras):
    close = df["close"]

    media_filtro = close.rolling(window=periodo_filtro, min_periods=periodo_filtro).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    coincide_hora = pd.Series(_hora_coincide(df.index, hora_ref), index=df.index)

    es_barra_entrada_dia = (dow == dia_entrada) & coincide_hora
    es_barra_salida_dia = (dow == dia_salida) & coincide_hora

    por_encima_filtro = close > media_filtro

    out = pd.DataFrame(index=df.index)
    out["media_filtro"] = media_filtro
    out["dow"] = dow
    out["coincide_hora"] = coincide_hora.astype(int)
    out["es_barra_entrada_dia"] = es_barra_entrada_dia.astype(int)
    out["es_barra_salida_dia"] = es_barra_salida_dia.astype(int)
    out["por_encima_filtro"] = por_encima_filtro.astype(int)

    return out


def generate_signals(df, dia_entrada, dia_salida, hora_ref, periodo_filtro, max_barras):
    close = df["close"]
    n = len(df)

    ind = indicators(df, dia_entrada, dia_salida, hora_ref, periodo_filtro, max_barras)

    candidato_entrada = (ind["es_barra_entrada_dia"] == 1) & (ind["por_encima_filtro"] == 1)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    candidato_entrada_arr = candidato_entrada.to_numpy()
    es_barra_salida_dia_arr = (ind["es_barra_salida_dia"] == 1).to_numpy()

    for i in range(n):
        if not en_posicion:
            if candidato_entrada_arr[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salida_por_calendario = es_barra_salida_dia_arr[i]
            salida_por_tiempo = barras_en_posicion >= max_barras

            if salida_por_calendario or salida_por_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits