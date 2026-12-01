import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (11, 17, "int"),
    "hora_apertura": (7, 11, "int"),
}


def indicators(df, hora_cierre, hora_apertura):
    hora = pd.Series(df.index.hour, index=df.index).astype(float)
    dist_hora_cierre = hora - float(hora_cierre)
    dist_hora_apertura = hora - float(hora_apertura)
    es_hora_cierre = (dist_hora_cierre == 0.0).astype(float)
    es_hora_apertura = (dist_hora_apertura == 0.0).astype(float)

    out = pd.DataFrame(
        {
            "hora": hora,
            "dist_hora_cierre": dist_hora_cierre,
            "dist_hora_apertura": dist_hora_apertura,
            "es_hora_cierre": es_hora_cierre,
            "es_hora_apertura": es_hora_apertura,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, hora_apertura):
    ind = indicators(df, hora_cierre, hora_apertura)

    entries = (ind["es_hora_cierre"] > 0.5).fillna(False).astype(bool)
    exits = (ind["es_hora_apertura"] > 0.5).fillna(False).astype(bool)

    return entries, exits