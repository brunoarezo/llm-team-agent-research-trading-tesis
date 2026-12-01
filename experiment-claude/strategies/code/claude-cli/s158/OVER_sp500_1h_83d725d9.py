import pandas as pd
import numpy as np
import math

# Hora fija (no optimizada) que ancla el corte: la barra de 1h que contiene el
# cierre de contado europeo (Xetra/Fráncfort, ~17:30 hora local del feed).
# No se declara como parámetro porque la tesis exige un corte fijo, no
# optimizado; lo único que varía es la duración de la tenencia y el filtro
# de caída.
HORA_CIERRE_EUROPEO = 17

PARAM_SPACE = {
    "hold_bars": (6, 24, "int"),      # barras (horas) de tenencia hasta la reapertura europea siguiente
    "filtro_n": (2, 15, "int"),        # ventana de barras para medir la caída reciente
    "umbral": (0.5, 5.0, "float"),      # caída máxima tolerada (en %) en las últimas filtro_n barras
}


def indicators(df, hold_bars, filtro_n, umbral):
    close = df["close"]

    # Retorno acumulado (en %) de las últimas filtro_n barras, sin mirar el futuro.
    retorno_acumulado = (close / close.shift(filtro_n) - 1.0) * 100.0

    # Marca continua (0/1) de si la barra actual es la que contiene el cierre
    # de contado europeo (corte fijo, no optimizado).
    es_hora_cierre = pd.Series(
        (df.index.hour == HORA_CIERRE_EUROPEO).astype(float),
        index=df.index,
    )

    # Umbral negativo expuesto como serie continua para poder auditarlo.
    umbral_negativo = pd.Series(-float(umbral), index=df.index)

    out = pd.DataFrame(
        {
            "retorno_acumulado": retorno_acumulado,
            "es_hora_cierre": es_hora_cierre,
            "umbral_negativo": umbral_negativo,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hold_bars, filtro_n, umbral):
    ind = indicators(df, hold_bars, filtro_n, umbral)

    es_hora_cierre = ind["es_hora_cierre"] > 0.5
    no_caida_vertical = ind["retorno_acumulado"] >= -float(umbral)

    entries = (es_hora_cierre & no_caida_vertical).fillna(False)

    # Salida: hold_bars barras después de cada entrada (tenencia fija que
    # abarca la ventana nocturna hasta la reapertura europea siguiente).
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits