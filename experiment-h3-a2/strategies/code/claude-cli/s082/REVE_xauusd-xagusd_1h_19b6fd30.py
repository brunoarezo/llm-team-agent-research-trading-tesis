import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "vol_n": (5, 40, "int"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, vol_n, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desviacion

    ret_b = np.log(close_b) - np.log(close_b.shift(1))
    vol_b = ret_b.rolling(window=vol_n, min_periods=vol_n).std()
    vol_mediana = vol_b.rolling(window=250, min_periods=250).median()
    filtro_liquidacion = vol_b > vol_mediana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["vol_b"] = vol_b
    out["vol_mediana"] = vol_mediana
    out["filtro_liquidacion"] = filtro_liquidacion
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, vol_n, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, vol_n, hold_max)
    z = ind["z"]
    filtro = ind["filtro_liquidacion"]

    valido = z.notna() & filtro.notna()

    entradas_largo = valido & filtro & (z <= -umbral_z)
    entradas_corto = valido & filtro & (z >= umbral_z)

    # Exclusividad estricta entre señales de entrada (por construcción no se
    # solapan al ser umbrales de signo opuesto, pero se refuerza aquí).
    entradas_largo = entradas_largo & ~entradas_corto

    z_valido = z.notna()
    salidas_largo = z_valido & (z >= -umbral_salida)
    salidas_corto = z_valido & (z <= umbral_salida)

    # Gestión de barras en posición para forzar salida tras hold_max barras
    n = len(df_a)
    idx = df_a.index

    salida_largo_final = pd.Series(False, index=idx)
    salida_corto_final = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_largo = 0
    barras_en_corto = 0

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_largo_arr = salidas_largo.to_numpy()
    salidas_corto_arr = salidas_corto.to_numpy()

    salida_largo_out = np.zeros(n, dtype=bool)
    salida_corto_out = np.zeros(n, dtype=bool)
    entradas_largo_out = np.zeros(n, dtype=bool)
    entradas_corto_out = np.zeros(n, dtype=bool)

    for i in range(n):
        # Procesar salidas primero si hay posición abierta
        if en_largo:
            barras_en_largo += 1
            if salidas_largo_arr[i] or barras_en_largo >= hold_max:
                salida_largo_out[i] = True
                en_largo = False
                barras_en_largo = 0

        if en_corto:
            barras_en_corto += 1
            if salidas_corto_arr[i] or barras_en_corto >= hold_max:
                salida_corto_out[i] = True
                en_corto = False
                barras_en_corto = 0

        # Procesar entradas solo si no hay posición abierta en esa dirección,
        # y nunca en la misma barra en la que se acaba de salir de la contraria
        if not en_largo and not en_corto:
            if entradas_largo_arr[i]:
                entradas_largo_out[i] = True
                en_largo = True
                barras_en_largo = 0
            elif entradas_corto_arr[i]:
                entradas_corto_out[i] = True
                en_corto = True
                barras_en_corto = 0

    entradas_largo_final = pd.Series(entradas_largo_out, index=idx)
    entradas_corto_final = pd.Series(entradas_corto_out, index=idx)
    salidas_largo_final = pd.Series(salida_largo_out, index=idx)
    salidas_corto_final = pd.Series(salida_corto_out, index=idx)

    return entradas_largo_final, salidas_largo_final, entradas_corto_final, salidas_corto_final