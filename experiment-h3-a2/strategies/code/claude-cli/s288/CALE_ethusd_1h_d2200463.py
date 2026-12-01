import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (12, 23, "int"),
    "hora_salida": (0, 11, "int"),
    "barras_cesion": (6, 48, "int"),
    "max_barras": (48, 96, "int"),
}


def indicators(df, hora_entrada, hora_salida, barras_cesion, max_barras):
    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour

    es_barra_entrada = (dow == 4) & (hour == hora_entrada)
    es_barra_salida = (dow == 0) & (hour == hora_salida)

    retorno_cesion = df["close"] / df["close"].shift(barras_cesion) - 1.0

    out = pd.DataFrame(index=idx)
    out["retorno_cesion"] = retorno_cesion
    out["es_barra_entrada"] = es_barra_entrada.astype(int)
    out["es_barra_salida"] = es_barra_salida.astype(int)
    return out


def generate_signals(df, hora_entrada, hora_salida, barras_cesion, max_barras):
    ind = indicators(df, hora_entrada, hora_salida, barras_cesion, max_barras)

    es_barra_entrada = ind["es_barra_entrada"].astype(bool)
    es_barra_salida = ind["es_barra_salida"].astype(bool)
    retorno_cesion = ind["retorno_cesion"]

    entries_raw = es_barra_entrada & (retorno_cesion < 0.0)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entries_raw_vals = entries_raw.to_numpy()
    es_barra_salida_vals = es_barra_salida.to_numpy()

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            forzar_salida = barras_en_posicion >= max_barras
            if es_barra_salida_vals[i] or forzar_salida:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0
            continue

        if entries_raw_vals[i]:
            entries[i] = True
            en_posicion = True
            barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits