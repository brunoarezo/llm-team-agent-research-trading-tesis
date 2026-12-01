import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "pct_inferior": (5.0, 30.0, "float"),
    "mult_rango": (1.2, 3.0, "float"),
    "mult_volumen": (1.2, 3.0, "float"),
    "n_barras": (10, 50, "int"),
    "h_barras": (3, 30, "int"),
}


def indicators(df, pct_inferior, mult_rango, mult_volumen, n_barras, h_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = (high - low).replace(0, np.nan)

    # Posición del cierre dentro del rango de la propia barra: 0 = mínimo, 1 = máximo
    pos_cierre = (close - low) / rango

    # True range clásico, usando el cierre anterior (dato ya cerrado)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Medianas calculadas SOLO sobre barras ya cerradas: se excluye la barra
    # actual desplazando la serie una posición antes de tomar la ventana móvil.
    tr_mediana_prev = tr.shift(1).rolling(window=n_barras, min_periods=n_barras).median()
    vol_mediana_prev = volume.shift(1).rolling(window=n_barras, min_periods=n_barras).median()

    ratio_rango = tr / tr_mediana_prev
    ratio_volumen = volume / vol_mediana_prev

    umbral_pos = pct_inferior / 100.0

    out = pd.DataFrame(index=df.index)
    out["pos_cierre"] = pos_cierre
    out["tr"] = tr
    out["tr_mediana_prev"] = tr_mediana_prev
    out["ratio_rango"] = ratio_rango
    out["volumen"] = volume
    out["vol_mediana_prev"] = vol_mediana_prev
    out["ratio_volumen"] = ratio_volumen
    out["umbral_pos"] = umbral_pos
    out["mult_rango"] = mult_rango
    out["mult_volumen"] = mult_volumen
    return out


def generate_signals(df, pct_inferior, mult_rango, mult_volumen, n_barras, h_barras):
    ind = indicators(df, pct_inferior, mult_rango, mult_volumen, n_barras, h_barras)

    condicion_cierre_bajo = ind["pos_cierre"] <= ind["umbral_pos"]
    condicion_rango_extremo = ind["ratio_rango"] > mult_rango
    condicion_volumen_extremo = ind["ratio_volumen"] > mult_volumen

    entradas_barra = condicion_cierre_bajo & condicion_rango_extremo & condicion_volumen_extremo
    entradas_barra = entradas_barra.fillna(False)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    high = df["high"].values
    entradas_arr = entradas_barra.values

    en_posicion = False
    barra_entrada_idx = -1
    maximo_entrada = -np.inf
    barras_desde_entrada = 0

    for i in range(n):
        if en_posicion:
            barras_desde_entrada += 1
            # Salida si el precio supera el máximo de la barra de entrada,
            # usando datos de la barra actual ya cerrada.
            if high[i] > maximo_entrada or barras_desde_entrada >= h_barras:
                salidas.iloc[i] = True
                en_posicion = False
                barra_entrada_idx = -1
                maximo_entrada = -np.inf
                barras_desde_entrada = 0
            continue

        if entradas_arr[i]:
            entradas.iloc[i] = True
            en_posicion = True
            barra_entrada_idx = i
            maximo_entrada = high[i]
            barras_desde_entrada = 0

    return entradas, salidas