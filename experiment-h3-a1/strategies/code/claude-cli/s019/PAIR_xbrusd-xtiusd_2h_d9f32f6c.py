import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 400, "int"),
    "q_bajo": (0.05, 0.30, "float"),
    "hold_max": (5, 60, "int"),
}


def _preparar(df_a, df_b, ventana, q_bajo):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    spread.name = "spread"

    q = min(max(float(q_bajo), 0.01), 0.49)

    mediana = spread.rolling(ventana, min_periods=ventana).median()
    banda_baja = spread.rolling(ventana, min_periods=ventana).quantile(q)
    banda_alta = spread.rolling(ventana, min_periods=ventana).quantile(1.0 - q)

    # Los niveles de referencia usan solo barras estrictamente anteriores a la actual,
    # de modo que la barra actual se compara contra un umbral ya conocido de antemano.
    mediana_ref = mediana.shift(1)
    banda_baja_ref = banda_baja.shift(1)
    banda_alta_ref = banda_alta.shift(1)

    salida = pd.DataFrame(index=idx)
    salida["spread"] = spread
    salida["mediana"] = mediana
    salida["banda_baja"] = banda_baja
    salida["banda_alta"] = banda_alta
    salida["mediana_ref"] = mediana_ref
    salida["banda_baja_ref"] = banda_baja_ref
    salida["banda_alta_ref"] = banda_alta_ref
    return salida


def indicators(df_a, df_b, ventana, q_bajo, hold_max):
    datos = _preparar(df_a, df_b, ventana, q_bajo)
    return datos[
        [
            "spread",
            "mediana",
            "banda_baja",
            "banda_alta",
            "mediana_ref",
            "banda_baja_ref",
            "banda_alta_ref",
        ]
    ].copy()


def generate_signals(df_a, df_b, ventana, q_bajo, hold_max):
    datos = _preparar(df_a, df_b, ventana, q_bajo)
    n = len(datos)

    spread = datos["spread"].to_numpy(copy=True)
    mediana_ref = datos["mediana_ref"].to_numpy(copy=True)
    banda_baja_ref = datos["banda_baja_ref"].to_numpy(copy=True)
    banda_alta_ref = datos["banda_alta_ref"].to_numpy(copy=True)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_pos = 0

    for i in range(n):
        s = spread[i]
        med = mediana_ref[i]
        bb = banda_baja_ref[i]
        ba = banda_alta_ref[i]

        valido = not (math.isnan(s) or math.isnan(med) or math.isnan(bb) or math.isnan(ba))
        salio_en_esta_barra = False

        if posicion == 1:
            barras_en_pos += 1
            if valido and (s >= med or barras_en_pos >= hold_max):
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
                salio_en_esta_barra = True
        elif posicion == -1:
            barras_en_pos += 1
            if valido and (s <= med or barras_en_pos >= hold_max):
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0
                salio_en_esta_barra = True

        if posicion == 0 and valido and not salio_en_esta_barra:
            if s < bb:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif s > ba:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=datos.index, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=datos.index, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=datos.index, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=datos.index, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto