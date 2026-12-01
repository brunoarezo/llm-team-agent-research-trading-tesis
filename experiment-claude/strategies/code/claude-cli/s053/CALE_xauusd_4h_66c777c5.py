import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (2, 4, "int"),      # 0=lunes ... 4=viernes; por defecto jueves=3
    "dia_salida": (3, 5, "int"),       # 0=lunes ... 6=domingo; usamos mod 7, por defecto viernes=4
    "ma_n": (5, 60, "int"),            # media móvil de barras 4h para filtro de tendencia
    "hold_max": (6, 60, "int"),        # máximo de barras 4h en la posición (salida forzada)
}


def indicators(df, dia_entrada, dia_salida, ma_n, hold_max):
    close = df["close"]

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    por_encima_ma = (close > ma).astype(float)

    dow = pd.Series(df.index.dayofweek, index=df.index).astype(float)

    # marca de "primera barra del día" usando solo información pasada/actual
    fecha = pd.Series(df.index.date, index=df.index)
    es_primera_barra_dia = (fecha != fecha.shift(1)).astype(float)
    es_primera_barra_dia.iloc[0] = 1.0

    out = pd.DataFrame(
        {
            "ma": ma,
            "close_sobre_ma": por_encima_ma,
            "dow": dow,
            "es_primera_barra_dia": es_primera_barra_dia,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_entrada, dia_salida, ma_n, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, dia_entrada, dia_salida, ma_n, hold_max)
    dow = ind["dow"]
    es_primera_barra_dia = ind["es_primera_barra_dia"] > 0.5

    dia_entrada_mod = dia_entrada % 7
    dia_salida_mod = dia_salida % 7

    # filtro de tendencia: cierre de la barra PREVIA por encima de su media móvil
    close_prev = close.shift(1)
    ma_prev = ind["ma"].shift(1)
    filtro_tendencia = close_prev > ma_prev

    condicion_dia_entrada = (dow == dia_entrada_mod) & es_primera_barra_dia
    condicion_dia_salida = (dow == dia_salida_mod) & es_primera_barra_dia

    entries = (condicion_dia_entrada & filtro_tendencia).fillna(False)

    entries_arr = entries.to_numpy()
    salida_dia_arr = condicion_dia_salida.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if salida_dia_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits