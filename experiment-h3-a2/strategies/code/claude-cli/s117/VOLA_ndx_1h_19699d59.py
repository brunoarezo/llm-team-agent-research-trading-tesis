import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_contraccion": (4, 10, "int"),
    "l_referencia": (30, 80, "int"),
    "factor_contraccion": (0.4, 0.9, "float"),
    "h_max_barras": (6, 24, "int"),
}


def indicators(df, k_contraccion, l_referencia, factor_contraccion, h_max_barras):
    rng = df["high"] - df["low"]

    rango_medio_k = rng.rolling(window=k_contraccion, min_periods=k_contraccion).mean()
    rango_medio_l = rng.rolling(window=l_referencia, min_periods=l_referencia).mean()

    umbral_contraccion = rango_medio_l * factor_contraccion

    # Máximo y mínimo de las K barras cerradas ANTERIORES a la actual
    # (excluye la barra en curso para no usar información futura)
    max_k_prev = df["high"].rolling(window=k_contraccion, min_periods=k_contraccion).max().shift(1)
    min_k_prev = df["low"].rolling(window=k_contraccion, min_periods=k_contraccion).min().shift(1)

    contraccion_activa = rango_medio_k.shift(1) < umbral_contraccion.shift(1)
    ruptura_alcista = df["close"] > max_k_prev

    out = pd.DataFrame(index=df.index)
    out["rango_medio_k"] = rango_medio_k
    out["rango_medio_l"] = rango_medio_l
    out["umbral_contraccion"] = umbral_contraccion
    out["max_k_prev"] = max_k_prev
    out["min_k_prev"] = min_k_prev
    out["contraccion_activa"] = contraccion_activa.astype(float)
    out["ruptura_alcista"] = ruptura_alcista.astype(float)

    return out


def generate_signals(df, k_contraccion, l_referencia, factor_contraccion, h_max_barras):
    ind = indicators(df, k_contraccion, l_referencia, factor_contraccion, h_max_barras)

    señal_entrada_bruta = (ind["contraccion_activa"] > 0.5) & (ind["ruptura_alcista"] > 0.5)

    entradas = señal_entrada_bruta.fillna(False)
    entradas = entradas & entradas.notna()

    min_k_prev = ind["min_k_prev"]

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entradas_arr = entradas.to_numpy()
    close_arr = df["close"].to_numpy()
    min_k_arr = min_k_prev.to_numpy()
    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            umbral_min = min_k_arr[i]
            salida_por_ruptura_baja = (not np.isnan(umbral_min)) and (close_arr[i] < umbral_min)
            salida_por_tiempo = barras_en_posicion >= h_max_barras

            if salida_por_ruptura_baja or salida_por_tiempo:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entradas_arr[i]:
                en_posicion = True
                barras_en_posicion = 0

    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas