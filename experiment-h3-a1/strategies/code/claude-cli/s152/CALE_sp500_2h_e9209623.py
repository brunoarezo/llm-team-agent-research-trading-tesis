import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (10, 22, "int"),      # hora (0-23) a partir de la cual se busca la barra de entrada el viernes
    "hora_salida": (0, 14, "int"),        # hora (0-23) a partir de la cual se busca la barra de salida el lunes
    "ret_min": (-0.05, 0.03, "float"),    # retorno mínimo acumulado de la semana para permitir la entrada
    "lookback_semana": (8, 80, "int"),    # nº de barras hacia atrás usadas para medir el retorno de la semana
    "max_barras": (3, 40, "int"),         # nº máximo de barras en posición antes de salida forzosa
}


def _primera_barra_del_dia(df, dow, hora):
    """
    Devuelve una Serie booleana True en la primera barra de cada día de la
    semana `dow` (0=lunes, 4=viernes) cuya hora sea >= `hora`.
    Es causal: para saber si una barra es "la primera" solo se compara con
    la barra INMEDIATAMENTE ANTERIOR (shift(1), pasado), nunca con barras
    futuras.
    """
    idx = df.index
    es_dow = idx.dayofweek == dow
    hora_ok = idx.hour >= hora
    candidata = es_dow & hora_ok

    fecha_ns = idx.normalize().astype("int64")
    clave = pd.Series(np.where(candidata, fecha_ns, -1), index=idx)
    clave_prev = clave.shift(1)
    clave_prev = clave_prev.fillna(-2)

    es_primera = candidata & (clave.to_numpy() != clave_prev.to_numpy())
    return pd.Series(es_primera, index=idx)


def indicators(df, hora_entrada, hora_salida, ret_min, lookback_semana, max_barras):
    close = df["close"]

    ret_semana = close.pct_change(lookback_semana)

    viernes_candidata = _primera_barra_del_dia(df, dow=4, hora=hora_entrada)
    lunes_candidata = _primera_barra_del_dia(df, dow=0, hora=hora_salida)

    out = pd.DataFrame(index=df.index)
    out["ret_semana"] = ret_semana
    out["viernes_candidata"] = viernes_candidata.astype(float)
    out["lunes_candidata"] = lunes_candidata.astype(float)
    out["dow"] = df.index.dayofweek.astype(float)
    out["hour"] = df.index.hour.astype(float)
    return out


def generate_signals(df, hora_entrada, hora_salida, ret_min, lookback_semana, max_barras):
    ind = indicators(df, hora_entrada, hora_salida, ret_min, lookback_semana, max_barras)

    n = len(df)
    viernes_candidata = ind["viernes_candidata"].to_numpy().astype(bool)
    lunes_candidata = ind["lunes_candidata"].to_numpy().astype(bool)
    ret_semana = ind["ret_semana"].to_numpy()

    entrada_valida = viernes_candidata & ~np.isnan(ret_semana) & (ret_semana >= ret_min)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0
    entry_pos = -1

    for i in range(n):
        if not en_posicion:
            if entrada_valida[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0
                entry_pos = i
        else:
            barras_en_posicion += 1
            salida_por_lunes = lunes_candidata[i] and i > entry_pos
            salida_forzosa = barras_en_posicion >= max_barras
            if salida_por_lunes or salida_forzosa:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                entry_pos = -1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits