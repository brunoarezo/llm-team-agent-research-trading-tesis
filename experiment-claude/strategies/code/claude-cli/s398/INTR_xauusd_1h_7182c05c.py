import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (8, 18, "int"),
    "ventana_previa": (2, 12, "int"),
    "banda_bps": (20, 350, "float"),
    "hold_barras": (1, 10, "int"),
}


def indicators(df, hora_entrada, ventana_previa, banda_bps, hold_barras):
    close = df["close"]

    retorno_previo_bps = (close / close.shift(ventana_previa) - 1.0) * 10000.0

    hora = df.index.hour
    es_hora_entrada = pd.Series(hora == hora_entrada, index=df.index)

    dentro_de_banda = retorno_previo_bps.abs() <= banda_bps

    out = pd.DataFrame(index=df.index)
    out["retorno_previo_bps"] = retorno_previo_bps
    out["es_hora_entrada"] = es_hora_entrada
    out["dentro_de_banda"] = dentro_de_banda
    return out


def generate_signals(df, hora_entrada, ventana_previa, banda_bps, hold_barras):
    ind = indicators(df, hora_entrada, ventana_previa, banda_bps, hold_barras)

    es_hora_entrada = ind["es_hora_entrada"]
    dentro_de_banda = ind["dentro_de_banda"].fillna(False)

    entries = (es_hora_entrada & dentro_de_banda).fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = np.zeros(n, dtype=bool)
    for idx in entry_idx:
        target = idx + hold_barras
        if target < n:
            exits[target] = True
        else:
            exits[n - 1] = True

    exits = pd.Series(exits, index=df.index)

    return entries, exits