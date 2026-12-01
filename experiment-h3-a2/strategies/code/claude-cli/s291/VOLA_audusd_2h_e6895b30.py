import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_mediana": (10, 60, "int"),
    "k_expansion": (1.3, 3.0, "float"),
    "n_ticks": (10, 60, "int"),
    "h_barras": (3, 30, "int"),
}


def indicators(df, n_mediana, k_expansion, n_ticks, h_barras):
    rango = df["high"] - df["low"]
    mediana_rango = rango.shift(1).rolling(n_mediana, min_periods=n_mediana).median()

    volumen = df["volume"]
    mediana_volumen = volumen.shift(1).rolling(n_ticks, min_periods=n_ticks).median()

    rango_prev = rango.shift(1)
    mediana_rango_prev = mediana_rango.shift(1)
    volumen_prev = volumen.shift(1)
    mediana_volumen_prev = mediana_volumen.shift(1)

    es_expansion_prev = (rango_prev > k_expansion * mediana_rango_prev) & (
        volumen_prev > mediana_volumen_prev
    )

    punto_medio = (df["high"] + df["low"]) / 2.0
    es_contraccion_actual = (rango < mediana_rango) & (df["close"] < punto_medio)

    max_expansion_prev = df["high"].shift(1)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["mediana_rango"] = mediana_rango
    out["volumen"] = volumen
    out["mediana_volumen"] = mediana_volumen
    out["rango_prev"] = rango_prev
    out["volumen_prev"] = volumen_prev
    out["es_expansion_prev"] = es_expansion_prev.astype(float)
    out["punto_medio"] = punto_medio
    out["es_contraccion_actual"] = es_contraccion_actual.astype(float)
    out["max_expansion_prev"] = max_expansion_prev
    return out


def generate_signals(df, n_mediana, k_expansion, n_ticks, h_barras):
    ind = indicators(df, n_mediana, k_expansion, n_ticks, h_barras)

    entradas = (ind["es_expansion_prev"] > 0) & (ind["es_contraccion_actual"] > 0)
    entradas = entradas.fillna(False)

    nivel_salida = ind["max_expansion_prev"]

    salidas = pd.Series(False, index=df.index)
    n = len(df)
    en_posicion = False
    barras_en_posicion = 0
    nivel_objetivo = np.nan

    idx = df.index
    close_vals = df["close"].values
    entradas_vals = entradas.values
    nivel_vals = nivel_objetivo
    nivel_arr = nivel_salida.values

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if (close_vals[i] > nivel_objetivo) or (barras_en_posicion >= h_barras):
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                nivel_objetivo = np.nan
            continue

        if entradas_vals[i]:
            en_posicion = True
            barras_en_posicion = 0
            nivel_objetivo = nivel_arr[i]

    return entradas, salidas