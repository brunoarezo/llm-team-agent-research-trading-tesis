import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_entrada": (0, 6, "int"),
    "hora_entrada": (0, 20, "int"),
    "n_prev": (2, 12, "int"),
    "umbral_caida": (1.0, 15.0, "float"),
    "hold_bars": (2, 15, "int"),
}


def _hora_valida(hora_entrada):
    # El timeframe es 4h, por lo que las horas de barra disponibles son
    # 0, 4, 8, 12, 16, 20. Se redondea el parámetro explorado al múltiplo
    # de 4 más cercano hacia abajo para garantizar que exista coincidencia
    # exacta con las horas reales presentes en el índice.
    return int((hora_entrada // 4) * 4)


def indicators(df, dia_entrada, hora_entrada, n_prev, umbral_caida, hold_bars):
    close = df["close"]

    # Retorno de las ultimas n_prev barras cerradas antes de la barra actual.
    # shift(1) excluye la barra en curso; el retorno usa solo cierres pasados.
    prev_close = close.shift(1)
    prev_close_n = close.shift(1 + n_prev)
    retorno_previo = (prev_close / prev_close_n - 1.0) * 100.0

    hora_ok = float(_hora_valida(hora_entrada))
    dia_actual = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    hora_actual = pd.Series(df.index.hour, index=df.index).astype(float)

    out = pd.DataFrame(index=df.index)
    out["retorno_previo"] = retorno_previo
    out["dia_actual"] = dia_actual
    out["hora_actual"] = hora_actual
    out["hora_objetivo"] = hora_ok
    out["dia_objetivo"] = float(dia_entrada)
    out["umbral_caida_neg"] = -float(umbral_caida)
    return out


def generate_signals(df, dia_entrada, hora_entrada, n_prev, umbral_caida, hold_bars):
    ind = indicators(df, dia_entrada, hora_entrada, n_prev, umbral_caida, hold_bars)

    dia_ok = ind["dia_actual"] == ind["dia_objetivo"]
    hora_ok = ind["hora_actual"] == ind["hora_objetivo"]
    no_desplome = ind["retorno_previo"] >= ind["umbral_caida_neg"]

    # Se exige que exista suficiente historia (n_prev barras cerradas previas)
    # antes de habilitar la senal.
    datos_suficientes = ind["retorno_previo"].notna()

    entries = dia_ok & hora_ok & no_desplome & datos_suficientes
    entries = entries.fillna(False)

    # Salida por tiempo fijo: hold_bars barras despues de cada entrada.
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    entries = entries.astype(bool)

    return entries, exits