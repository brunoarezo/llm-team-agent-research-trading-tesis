import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_dia_max": (-0.02, 0.02, "float"),
    "hora_cierre": (15, 19, "int"),
    "hora_apertura": (7, 11, "int"),
    "barras_hold": (1, 6, "int"),
}


def _ret_dia_sesion(df, hora_apertura):
    # Open de la barra de apertura de cada sesión de contado (hora_apertura).
    # Se propaga hacia adelante SOLO dentro del mismo día natural, usando
    # exclusivamente el valor de la barra en que ocurrió esa apertura
    # (ya conocido en ese instante) -> sin mirar al futuro.
    dia = df.index.normalize()
    open_en_apertura = df["open"].where(df.index.hour == hora_apertura)
    open_dia = open_en_apertura.groupby(dia).ffill()

    # Retorno de la sesión diurna en curso hasta la barra actual (barra ya
    # cerrada), respecto a la apertura de esa misma sesión.
    ret_dia = df["close"] / open_dia - 1.0
    return ret_dia, open_dia


def indicators(df, ret_dia_max, hora_cierre, hora_apertura, barras_hold):
    ret_dia, open_dia = _ret_dia_sesion(df, hora_apertura)

    es_barra_cierre = (df.index.hour == hora_cierre).astype(int)
    es_barra_apertura = (df.index.hour == hora_apertura).astype(int)

    out = pd.DataFrame(index=df.index)
    out["open_sesion"] = open_dia
    out["ret_dia"] = ret_dia
    out["es_barra_cierre"] = es_barra_cierre
    out["es_barra_apertura"] = es_barra_apertura
    out["ret_dia_max"] = ret_dia_max
    out["barras_hold"] = barras_hold
    return out


def generate_signals(df, ret_dia_max, hora_cierre, hora_apertura, barras_hold):
    ret_dia, _ = _ret_dia_sesion(df, hora_apertura)

    es_barra_cierre = df.index.hour == hora_cierre

    condicion_prima = ret_dia <= ret_dia_max

    entries = pd.Series(
        es_barra_cierre & condicion_prima.fillna(False).to_numpy(),
        index=df.index,
    )

    # Salida en la barra que corresponde a la apertura de la siguiente
    # sesión de contado; barras_hold fija cuántas barras hacia adelante
    # se mantiene la posición desde la señal de cierre (límite duro incluido).
    exits = entries.shift(barras_hold, fill_value=False)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits