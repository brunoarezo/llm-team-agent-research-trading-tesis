import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (30, 300, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "max_barras": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, max_barras):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desviacion

    horas = idx.hour
    sesion_activa = pd.Series((horas >= 7) & (horas < 21), index=idx)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["sesion_activa"] = sesion_activa
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, max_barras)
    idx = ind.index
    z = ind["z"]
    sesion = ind["sesion_activa"]

    z_prev = z.shift(1)

    cruce_abajo = (z_prev >= -z_entrada) & (z < -z_entrada)
    cruce_arriba = (z_prev <= z_entrada) & (z > z_entrada)

    condicion_largo = (cruce_abajo & sesion & z.notna() & z_prev.notna()).fillna(False)
    condicion_corto = (cruce_arriba & sesion & z.notna() & z_prev.notna()).fillna(False)

    n = len(idx)
    z_vals = z.to_numpy()
    largo_vals = condicion_largo.to_numpy()
    corto_vals = condicion_corto.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        posicion_previa = posicion

        if posicion == 1:
            barras_en_posicion += 1
            zi_valida = not np.isnan(zi)
            if (zi_valida and abs(zi) < z_salida) or barras_en_posicion >= max_barras:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            zi_valida = not np.isnan(zi)
            if (zi_valida and abs(zi) < z_salida) or barras_en_posicion >= max_barras:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

        if posicion_previa == 0:
            if largo_vals[i]:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif corto_vals[i]:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto