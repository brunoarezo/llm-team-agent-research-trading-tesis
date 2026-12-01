import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dow_entrada": (3.0, 5.0, "float"),
    "hora_entrada_min": (10.0, 15.0, "float"),
    "hora_salida_max": (0.0, 4.0, "float"),
    "hold_max": (10, 30, "int"),
}


def _dow_hour(df):
    idx = df.index
    dow = pd.Series(idx.dayofweek.astype(float), index=idx)
    hour = pd.Series(idx.hour.astype(float) + idx.minute.astype(float) / 60.0, index=idx)
    return dow, hour


def indicators(df, dow_entrada, hora_entrada_min, hora_salida_max, hold_max):
    dow, hour = _dow_hour(df)

    dow_next = dow.shift(-1)
    dow_next_valid = dow_next.notna()
    dow_next_safe = dow_next.where(dow_next_valid, dow)

    es_ultima_del_dia_objetivo = (
        (dow == dow_entrada)
        & (hour >= hora_entrada_min)
        & (dow_next_valid)
        & (dow_next_safe != dow)
    )

    es_primera_del_dia_siguiente = (
        (dow != dow.shift(1).fillna(dow))
        & (hour <= hora_salida_max)
    )
    es_primera_del_dia_siguiente = es_primera_del_dia_siguiente.fillna(False)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["hour"] = hour
    out["dow_next"] = dow_next
    out["es_entrada_candidata"] = es_ultima_del_dia_objetivo.astype(float)
    out["es_salida_candidata"] = es_primera_del_dia_siguiente.astype(float)
    return out


def generate_signals(df, dow_entrada, hora_entrada_min, hora_salida_max, hold_max):
    ind = indicators(df, dow_entrada, hora_entrada_min, hora_salida_max, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entrada_candidata = ind["es_entrada_candidata"].astype(bool).values
    salida_candidata = ind["es_salida_candidata"].astype(bool).values

    en_posicion = False
    barras_en_posicion = 0
    idx_entrada = -1

    for i in range(n):
        if not en_posicion:
            if entrada_candidata[i]:
                dow_i = ind["dow"].iloc[i]
                dow_next_i = ind["dow_next"].iloc[i]
                if not pd.isna(dow_next_i) and dow_next_i != dow_i:
                    entries.iloc[i] = True
                    en_posicion = True
                    barras_en_posicion = 0
                    idx_entrada = i
        else:
            barras_en_posicion += 1
            forzar_cierre = barras_en_posicion >= hold_max
            if salida_candidata[i] or forzar_cierre:
                exits.iloc[i] = True
                en_posicion = False
                idx_entrada = -1

    if en_posicion and idx_entrada != -1:
        exits.iloc[n - 1] = True

    return entries, exits