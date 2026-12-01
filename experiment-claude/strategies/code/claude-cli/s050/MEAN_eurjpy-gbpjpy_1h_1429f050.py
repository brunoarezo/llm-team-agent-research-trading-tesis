import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.0, "float"),
    "max_barras": (10, 120, "int"),
    "percentil_min_disp": (5, 40, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, max_barras, percentil_min_disp):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desviacion

    umbral_dispersion = desviacion.rolling(window=500, min_periods=ventana).quantile(
        percentil_min_disp / 100.0
    )
    dispersion_activa = desviacion > umbral_dispersion

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["umbral_dispersion"] = umbral_dispersion
    out["dispersion_activa"] = dispersion_activa

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z, max_barras, percentil_min_disp):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, max_barras, percentil_min_disp)
    z = ind["z"]
    dispersion_activa = ind["dispersion_activa"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    disp_vals = dispersion_activa.to_numpy()

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        disp_i = disp_vals[i]

        if np.isnan(zi) or not disp_i:
            if posicion == 1:
                barras_en_posicion += 1
            elif posicion == -1:
                barras_en_posicion += 1
            continue

        if posicion == 0:
            if zi < -umbral_z:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_z:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida_z or barras_en_posicion >= max_barras:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida_z or barras_en_posicion >= max_barras:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto