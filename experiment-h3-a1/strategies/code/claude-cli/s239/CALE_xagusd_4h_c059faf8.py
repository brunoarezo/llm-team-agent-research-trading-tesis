import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),   # 0=lunes ... 4=viernes; centrado en martes=1
    "dia_salida": (0, 4, "int"),    # centrado en jueves=3
    "hora_entrada": (0, 20, "int"), # hora del día (0,4,8,12,16,20) filtrada luego
    "periodo_ma": (5, 30, "int"),   # M barras de la media móvil de estructura
    "hold_max": (6, 30, "int"),     # barras 4h máximas en la posición (~1 a 5 dias)
}


def _hora_valida(idx_hours, hora_entrada):
    # Ajusta la hora objetivo a una de las horas realmente presentes en el índice
    # (evita que un hora_entrada arbitrario no calce nunca con ninguna barra).
    horas_disponibles = sorted(idx_hours.unique())
    if len(horas_disponibles) == 0:
        return hora_entrada
    diffs = [abs(h - hora_entrada) for h in horas_disponibles]
    return horas_disponibles[int(np.argmin(diffs))]


def indicators(df, dia_entrada, dia_salida, hora_entrada, periodo_ma, hold_max):
    close = df["close"]

    ma_estructura = close.rolling(window=periodo_ma, min_periods=periodo_ma).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    hora_objetivo = _hora_valida(hour, hora_entrada)

    es_dia_entrada = (dow == dia_entrada).astype(int)
    es_dia_salida = (dow == dia_salida).astype(int)
    es_hora_objetivo = (hour == hora_objetivo).astype(int)

    close_prev = close.shift(1)
    ma_prev = ma_estructura.shift(1)
    estructura_alcista = (close_prev > ma_prev).astype(int)

    out = pd.DataFrame(index=df.index)
    out["ma_estructura"] = ma_estructura
    out["dow"] = dow
    out["hour"] = hour
    out["hora_objetivo"] = hora_objetivo
    out["es_dia_entrada"] = es_dia_entrada
    out["es_dia_salida"] = es_dia_salida
    out["es_hora_objetivo"] = es_hora_objetivo
    out["estructura_alcista"] = estructura_alcista
    return out


def generate_signals(df, dia_entrada, dia_salida, hora_entrada, periodo_ma, hold_max):
    ind = indicators(df, dia_entrada, dia_salida, hora_entrada, periodo_ma, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    condicion_entrada_base = (
        (ind["es_dia_entrada"] == 1)
        & (ind["es_hora_objetivo"] == 1)
        & (ind["estructura_alcista"] == 1)
    )

    condicion_salida_dia = (
        (ind["es_dia_salida"] == 1)
        & (ind["es_hora_objetivo"] == 1)
    )

    entradas_idx = np.flatnonzero(condicion_entrada_base.to_numpy())

    posicion_abierta = False
    barra_entrada = -1

    salida_dia_arr = condicion_salida_dia.to_numpy()
    entrada_base_arr = condicion_entrada_base.to_numpy()

    for i in range(n):
        if not posicion_abierta:
            if entrada_base_arr[i]:
                entries.iat[i] = True
                posicion_abierta = True
                barra_entrada = i
        else:
            barras_transcurridas = i - barra_entrada
            salida_por_calendario = salida_dia_arr[i] and barras_transcurridas > 0
            salida_por_tiempo = barras_transcurridas >= hold_max
            if salida_por_calendario or salida_por_tiempo:
                exits.iat[i] = True
                posicion_abierta = False
                barra_entrada = -1

    return entries, exits