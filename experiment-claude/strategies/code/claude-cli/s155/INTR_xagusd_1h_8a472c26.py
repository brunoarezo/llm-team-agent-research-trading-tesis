import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (2, 10, "int"),      # hora UTC del tramo Asia-Europa (previo a apertura de Londres)
    "hold_bars": (2, 12, "int"),         # barras en posicion, cubre la apertura europea
    "hora_cierre_dia": (15, 23, "int"),  # hora UTC que marca el fin de la jornada de negociacion (salida forzada)
}


def indicators(df, hora_entrada, hold_bars, hora_cierre_dia):
    # Valores continuos/intermedios: la hora UTC de cada barra (dato presente,
    # nunca futuro) y los flags horarios que alimentan las señales.
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["es_hora_entrada"] = (hour == hora_entrada).astype(int)
    out["es_hora_cierre_dia"] = (hour == hora_cierre_dia).astype(int)
    return out


def generate_signals(df, hora_entrada, hold_bars, hora_cierre_dia):
    hour = pd.Series(df.index.hour, index=df.index)

    # Entrada: unica condicion es que la barra actual caiga en la hora UTC
    # objetivo del tramo de traspaso Asia-Europa. Solo usa el timestamp de la
    # propia barra, nunca datos posteriores.
    entries = (hour == hora_entrada).fillna(False)

    # Salida por tiempo: hold_bars barras despues de la entrada. Se construye
    # desplazando la señal de entrada hacia adelante (shift positivo = mirar
    # al pasado), lo cual NO introduce información futura.
    exit_by_hold = entries.shift(hold_bars).fillna(False)

    # Salida forzada de fin de jornada: en vez de comparar con la fecha de la
    # SIGUIENTE barra (lo que exigiría shift(-1) y usaría datos futuros), el
    # cierre de la jornada de negociación se define como un parámetro fijo de
    # hora UTC. Así "es la última barra del día" se decide únicamente con la
    # hora de la barra actual, sin mirar hacia adelante.
    exit_by_session_close = (hour == hora_cierre_dia).fillna(False)

    exits = (exit_by_hold | exit_by_session_close).astype(bool)
    entries = entries.astype(bool)

    return entries, exits