import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),      # 0=lunes ... 4=viernes
    "dia_salida": (0, 4, "int"),       # 0=lunes ... 4=viernes
    "hora_entrada": (0, 20, "int"),    # hora del día (0,4,8,12,16,20 en tf 4h)
    "hold_bars": (2, 30, "int"),       # barras máximas en la posición (4h cada una)
    "direccion": (0, 1, "int"),        # 0 = largo spread (largo A/corto B), 1 = corto spread
}


def _build_common(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)
    spread = close_a - close_b

    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    return idx, spread, dow, hour


def indicators(df_a, df_b, dia_entrada, dia_salida, hora_entrada, hold_bars, direccion):
    idx, spread, dow, hour = _build_common(df_a, df_b)

    es_entrada = (dow == dia_entrada) & (hour == hora_entrada)
    es_salida_calendario = (dow == dia_salida) & (hour == hora_entrada)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["dow"] = dow.astype(float)
    out["hour"] = hour.astype(float)
    out["es_entrada"] = es_entrada.astype(float)
    out["es_salida_calendario"] = es_salida_calendario.astype(float)
    out["direccion"] = float(direccion)
    return out


def generate_signals(df_a, df_b, dia_entrada, dia_salida, hora_entrada, hold_bars, direccion):
    idx, spread, dow, hour = _build_common(df_a, df_b)
    n = len(idx)

    es_entrada = ((dow == dia_entrada) & (hour == hora_entrada)).to_numpy()
    es_salida_calendario = ((dow == dia_salida) & (hour == hora_entrada)).to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_pos = 0

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            salir = (barras_en_pos >= hold_bars) or bool(es_salida_calendario[i])
            if salir:
                if direccion == 0:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                en_posicion = False
                barras_en_pos = 0
                continue

        if not en_posicion and bool(es_entrada[i]):
            if direccion == 0:
                entradas_largo[i] = True
            else:
                entradas_corto[i] = True
            en_posicion = True
            barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto