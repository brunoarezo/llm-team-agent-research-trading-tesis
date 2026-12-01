import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (10, 20, "int"),
    "hora_salida": (4, 14, "int"),
}


def indicators(df, hora_cierre, hora_salida):
    hora = df.index.hour
    ind = pd.DataFrame(index=df.index)
    ind["hora"] = hora
    ind["dist_cierre"] = (hora - hora_cierre) % 24
    ind["dist_salida"] = (hora - hora_salida) % 24
    return ind


def generate_signals(df, hora_cierre, hora_salida):
    ind = indicators(df, hora_cierre, hora_salida)

    entries = (ind["hora"] == hora_cierre)
    exits = (ind["hora"] == hora_salida)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits