import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),   # 0=lunes ... 4=viernes
    "dia_salida": (0, 4, "int"),    # 0=lunes ... 4=viernes
    "hora_entrada": (0, 5, "int"),  # indice de barra 4h dentro del dia de sesion
}


def _bar_index_of_day(df):
    dates = df.index.normalize()
    grp = pd.Series(dates, index=df.index)
    return grp.groupby(grp).cumcount()


def indicators(df, dia_entrada, dia_salida, hora_entrada):
    dow = pd.Series(df.index.dayofweek, index=df.index)
    bar_idx = _bar_index_of_day(df)

    es_dia_entrada = (dow == dia_entrada).astype(int)
    es_dia_salida = (dow == dia_salida).astype(int)
    es_hora_entrada = (bar_idx == hora_entrada).astype(int)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["bar_idx_dia"] = bar_idx
    out["es_dia_entrada"] = es_dia_entrada
    out["es_dia_salida"] = es_dia_salida
    out["es_hora_entrada"] = es_hora_entrada
    return out


def generate_signals(df, dia_entrada, dia_salida, hora_entrada):
    ind = indicators(df, dia_entrada, dia_salida, hora_entrada)

    entries_raw = (ind["es_dia_entrada"] == 1) & (ind["es_hora_entrada"] == 1)
    exits_raw = (ind["es_dia_salida"] == 1) & (ind["es_hora_entrada"] == 1)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    for ts in df.index:
        if not en_posicion and entries_raw.loc[ts]:
            entries.loc[ts] = True
            en_posicion = True
        elif en_posicion and exits_raw.loc[ts]:
            exits.loc[ts] = True
            en_posicion = False

    return entries, exits