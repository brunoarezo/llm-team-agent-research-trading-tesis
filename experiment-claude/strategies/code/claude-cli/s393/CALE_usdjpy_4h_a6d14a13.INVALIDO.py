import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "hora_entrada": (0, 20, "int"),
    "hold_barras": (1, 6, "int"),
    "vent_filtro": (30, 120, "int"),
}


def indicators(df, dia_entrada, hora_entrada, hold_barras, vent_filtro):
    out = pd.DataFrame(index=df.index)
    out["media_filtro"] = df["close"].rolling(vent_filtro, min_periods=vent_filtro).mean()
    out["dia_semana"] = df.index.dayofweek
    out["hora"] = df.index.hour
    out["sobre_media"] = (df["close"] > out["media_filtro"]).astype(float)
    return out


def generate_signals(df, dia_entrada, hora_entrada, hold_barras, vent_filtro):
    media_filtro = df["close"].rolling(vent_filtro, min_periods=vent_filtro).mean()
    dia_semana = df.index.dayofweek
    hora = df.index.hour

    es_dia_hora = (dia_semana == dia_entrada) & (hora == hora_entrada)
    filtro_direccion = df["close"] > media_filtro

    entries = (es_dia_hora & filtro_direccion).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    idx_entradas = np.flatnonzero(entries.to_numpy())

    exits_arr = np.zeros(n, dtype=bool)
    for i in idx_entradas:
        j = i + hold_barras
        if j < n:
            exits_arr[j] = True

    exits = pd.Series(exits_arr, index=df.index, dtype=bool)

    return entries, exits