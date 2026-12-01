import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre": (0, 23, "int"),
    "ret_n": (3, 20, "int"),
    "ret_umbral": (0.005, 0.05, "float"),
    "hold_bars": (2, 24, "int"),
}


def indicators(df, hora_cierre, ret_n, ret_umbral, hold_bars):
    close = df["close"]

    # Retorno acumulado de las ultimas ret_n barras ya cerradas (sin usar
    # informacion futura: pct_change solo mira hacia atras).
    ret_reciente = close.pct_change(ret_n)

    # Marca de la barra que corresponde a la hora de cierre de la sesion
    # de contado japonesa.
    es_hora_cierre = (df.index.hour == hora_cierre).astype(float)

    # Umbral (constante) contra el que se compara el retorno reciente,
    # expuesto como serie para poder inspeccionarlo junto al retorno.
    umbral_negativo = pd.Series(-ret_umbral, index=df.index)

    out = pd.DataFrame(
        {
            "ret_reciente": ret_reciente,
            "es_hora_cierre": es_hora_cierre,
            "umbral_negativo": umbral_negativo,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, ret_n, ret_umbral, hold_bars):
    ind = indicators(df, hora_cierre, ret_n, ret_umbral, hold_bars)

    en_hora_cierre = ind["es_hora_cierre"] > 0.5
    sesion_tranquila = ind["ret_reciente"] > ind["umbral_negativo"]
    sesion_tranquila = sesion_tranquila.fillna(False)

    entries = (en_hora_cierre & sesion_tranquila).fillna(False)

    # Salida hold_bars barras despues de cada entrada (reapertura de
    # contado del dia siguiente). shift positivo solo usa datos pasados
    # trasladados hacia adelante, no informacion futura.
    exits = entries.shift(hold_bars, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits