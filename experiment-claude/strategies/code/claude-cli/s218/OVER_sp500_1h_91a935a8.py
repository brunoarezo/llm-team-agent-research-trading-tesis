import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 23, "int"),
    "hora_apertura": (0, 14, "int"),
    "hold_bars": (1, 3, "int"),
}


def indicators(df, hora_cierre, hora_apertura, hold_bars):
    horas = pd.Series(df.index.hour.astype(float), index=df.index, name="hora")

    es_cierre = (horas == float(hora_cierre)).astype(float)
    es_apertura = (horas == float(hora_apertura)).astype(float)

    posicion = pd.Series(np.arange(len(df), dtype=float), index=df.index)
    # marca la posicion de cada barra de apertura y la arrastra hacia
    # adelante (ffill usa solo informacion pasada, nunca futura)
    idx_ultima_apertura = posicion.where(es_apertura == 1.0)
    idx_ultima_apertura = idx_ultima_apertura.ffill()

    barras_desde_apertura = posicion - idx_ultima_apertura

    out = pd.DataFrame(
        {
            "hora": horas,
            "es_cierre": es_cierre,
            "es_apertura": es_apertura,
            "barras_desde_apertura": barras_desde_apertura,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, hora_apertura, hold_bars):
    ind = indicators(df, hora_cierre, hora_apertura, hold_bars)

    entries = (ind["es_cierre"] == 1.0)
    exits = (ind["barras_desde_apertura"] == float(hold_bars))

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits