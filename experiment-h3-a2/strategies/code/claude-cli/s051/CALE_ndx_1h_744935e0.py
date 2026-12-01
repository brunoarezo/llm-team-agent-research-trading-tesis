import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 17, "int"),
    "hora_salida": (8, 11, "int"),
    "tolerancia_salida": (0, 3, "int"),
}


def indicators(df, hora_entrada, hora_salida, tolerancia_salida):
    hora = df.index.hour
    dia_semana = df.index.dayofweek  # 0=lunes ... 4=viernes

    es_hora_entrada = (hora == hora_entrada).astype(int)
    es_hora_salida = (hora >= hora_salida) & (hora <= hora_salida + tolerancia_salida)
    es_hora_salida = es_hora_salida.astype(int)
    es_dia_habil = (dia_semana <= 4).astype(int)

    out = pd.DataFrame(
        {
            "hora": hora,
            "dia_semana": dia_semana,
            "es_hora_entrada": es_hora_entrada,
            "es_hora_salida": es_hora_salida,
            "es_dia_habil": es_dia_habil,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, hora_salida, tolerancia_salida):
    ind = indicators(df, hora_entrada, hora_salida, tolerancia_salida)

    entradas = (ind["es_hora_entrada"] == 1) & (ind["es_dia_habil"] == 1)

    salidas = ind["es_hora_salida"] == 1

    entradas = entradas.fillna(False).astype(bool)
    salidas = salidas.fillna(False).astype(bool)

    return entradas, salidas