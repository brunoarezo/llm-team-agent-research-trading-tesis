import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),   # 0=lunes ... 4=viernes (martes=1 por defecto)
    "hora_entrada": (0, 20, "int"), # hora del dia, se ajusta al bucket de 4h mas cercano por debajo
    "dia_salida": (0, 4, "int"),    # 0=lunes ... 4=viernes (jueves=3 por defecto)
    "hora_salida": (0, 20, "int"),  # hora del dia, se ajusta al bucket de 4h mas cercano por debajo
}


def indicators(df, dia_entrada, hora_entrada, dia_salida, hora_salida):
    idx = df.index

    dow = pd.Series(idx.dayofweek, index=idx).astype(float)
    hour = pd.Series(idx.hour, index=idx).astype(float)

    entry_hour_bucket = (int(hora_entrada) // 4) * 4
    exit_hour_bucket = (int(hora_salida) // 4) * 4

    # Posicion continua dentro de la semana, en horas transcurridas desde
    # el inicio del lunes (00:00). Es una funcion determinista de la marca
    # temporal de la barra, sin usar precios ni informacion futura.
    week_position_hours = dow * 24.0 + hour

    entry_threshold_hours = float(dia_entrada) * 24.0 + float(entry_hour_bucket)
    exit_threshold_hours = float(dia_salida) * 24.0 + float(exit_hour_bucket)

    distancia_a_entrada = week_position_hours - entry_threshold_hours
    distancia_a_salida = week_position_hours - exit_threshold_hours

    out = pd.DataFrame(
        {
            "dow": dow,
            "hour": hour,
            "week_position_hours": week_position_hours,
            "entry_threshold_hours": pd.Series(entry_threshold_hours, index=idx),
            "exit_threshold_hours": pd.Series(exit_threshold_hours, index=idx),
            "distancia_a_entrada": distancia_a_entrada,
            "distancia_a_salida": distancia_a_salida,
        },
        index=idx,
    )
    return out


def generate_signals(df, dia_entrada, hora_entrada, dia_salida, hora_salida):
    ind = indicators(df, dia_entrada, hora_entrada, dia_salida, hora_salida)

    dow = ind["dow"]
    distancia_a_entrada = ind["distancia_a_entrada"]
    distancia_a_salida = ind["distancia_a_salida"]

    # Entrada: coincidencia exacta con la barra 4h del dia_entrada/hora_entrada
    # de esa semana. Solo puede ocurrir una vez por semana (la barra cuya
    # marca temporal cae justo en ese punto), sin mirar precios futuros.
    entries = (distancia_a_entrada == 0) & (dow <= 4)

    # Salida: a partir de la barra 4h del dia_salida/hora_salida programada,
    # la senal de salida se mantiene activa el resto de la semana. Esto
    # cierra la posicion en la barra exacta si existe, o en la primera barra
    # disponible despues (incluida la ultima del viernes) si faltan datos.
    # Al llegar el lunes siguiente, dow vuelve a 0 y la distancia se hace
    # negativa de nuevo, reseteando la senal para la semana entrante.
    exits = (distancia_a_salida >= 0) & (dow <= 4)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits