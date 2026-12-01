import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_barras": (5, 60, "int"),
}


def _log_ratio(df_a, df_b):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)
    return np.log(close_a) - np.log(close_b)


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    r = _log_ratio(df_a, df_b)

    media = r.rolling(ventana, min_periods=ventana).mean().shift(1)
    desviacion = r.rolling(ventana, min_periods=ventana).std().shift(1)

    z = (r - media) / desviacion

    mediana_desv = desviacion.rolling(
        20 * ventana, min_periods=ventana
    ).median().shift(1)

    out = pd.DataFrame(index=r.index.copy())
    out["r"] = r
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["mediana_desviacion"] = mediana_desv
    out["dispersion_viva"] = desviacion > mediana_desv

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras)

    z = ind["z"]
    dispersion_viva = ind["dispersion_viva"].fillna(False)

    valido = z.notna() & dispersion_viva

    entradas_largo = valido & (z < -umbral_entrada)
    entradas_corto = valido & (z > umbral_entrada)

    entradas_largo = entradas_largo.fillna(False).copy()
    entradas_corto = entradas_corto.fillna(False).copy()

    n = len(z)
    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    entrada_largo_arr = entradas_largo.to_numpy().copy()
    entrada_corto_arr = entradas_corto.to_numpy().copy()
    salida_largo_arr = np.zeros(n, dtype=bool)
    salida_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        z_valido = not np.isnan(zi)

        if posicion == 1:
            barras_en_posicion += 1
            debe_salir = (z_valido and zi > -umbral_salida) or (
                barras_en_posicion >= max_barras
            )
            if debe_salir:
                salida_largo_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
                entrada_largo_arr[i] = False
                entrada_corto_arr[i] = False
                continue
            entrada_largo_arr[i] = False
            entrada_corto_arr[i] = False
            continue

        if posicion == -1:
            barras_en_posicion += 1
            debe_salir = (z_valido and zi < umbral_salida) or (
                barras_en_posicion >= max_barras
            )
            if debe_salir:
                salida_corto_arr[i] = True
                posicion = 0
                barras_en_posicion = 0
                entrada_largo_arr[i] = False
                entrada_corto_arr[i] = False
                continue
            entrada_largo_arr[i] = False
            entrada_corto_arr[i] = False
            continue

        # posicion == 0, plano
        if entrada_largo_arr[i] and entrada_corto_arr[i]:
            entrada_largo_arr[i] = False
            entrada_corto_arr[i] = False
        elif entrada_largo_arr[i]:
            posicion = 1
            barras_en_posicion = 0
        elif entrada_corto_arr[i]:
            posicion = -1
            barras_en_posicion = 0

    entradas_largo_final = pd.Series(entrada_largo_arr, index=z.index)
    entradas_corto_final = pd.Series(entrada_corto_arr, index=z.index)
    salidas_largo_final = pd.Series(salida_largo_arr, index=z.index)
    salidas_corto_final = pd.Series(salida_corto_arr, index=z.index)

    return (
        entradas_largo_final,
        salidas_largo_final,
        entradas_corto_final,
        salidas_corto_final,
    )