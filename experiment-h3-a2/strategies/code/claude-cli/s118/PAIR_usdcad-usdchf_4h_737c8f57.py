import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    """
    df_a = usdcad, df_b = usdchf.
    Calcula el cociente r = close(usdcad)/close(usdchf) sobre barras cerradas
    de 4h y su z-score con media y desviación móviles de `ventana` barras.
    Todo se calcula únicamente con información hasta la barra actual.
    """
    ratio = df_a["close"] / df_b["close"]
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()
    zscore = (ratio - media) / desv

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "media": media,
            "desv": desv,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    """
    Largo del spread (largo usdcad / corto usdchf) cuando z < -z_entrada.
    Corto del spread (corto usdcad / largo usdchf) cuando z > +z_entrada.
    Salida cuando |z| < z_salida o tras hold_max barras en posición.

    Se recorre la serie barra a barra manteniendo un estado de posición
    (0 = plano, 1 = largo spread, -1 = corto spread) para poder contar las
    barras transcurridas desde la entrada sin usar información futura.
    """
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max)
    z = ind["zscore"]
    idx = z.index
    n = len(z)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -z_entrada:
                posicion = 1
                barras_en_posicion = 0
                entradas_largo.iloc[i] = True
            elif zi > z_entrada:
                posicion = -1
                barras_en_posicion = 0
                entradas_corto.iloc[i] = True

        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto