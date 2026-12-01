import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (2, 8, "int"),
    "ventana_vol": (50, 200, "int"),
    "umbral_compresion": (0.4, 1.0, "float"),
    "ventana_filtro": (20, 100, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_barras, ventana_vol, umbral_compresion, ventana_filtro, hold_max):
    rango_rel = (df["high"] - df["low"]) / df["close"]
    mediana_rango = rango_rel.rolling(ventana_vol, min_periods=ventana_vol).median()
    ratio = rango_rel / mediana_rango
    comprimida = ratio < umbral_compresion
    n_comprimidas = comprimida.rolling(n_barras, min_periods=n_barras).sum()
    secuencia_comprimida = n_comprimidas >= n_barras
    media_filtro = df["close"].rolling(ventana_filtro, min_periods=ventana_filtro).mean()
    expansion = rango_rel > mediana_rango

    out = pd.DataFrame(index=df.index)
    out["rango_rel"] = rango_rel
    out["mediana_rango"] = mediana_rango
    out["ratio"] = ratio
    out["n_comprimidas"] = n_comprimidas
    out["secuencia_comprimida"] = secuencia_comprimida.astype(float)
    out["media_filtro"] = media_filtro
    out["expansion"] = expansion.astype(float)
    return out


def generate_signals(df, n_barras, ventana_vol, umbral_compresion, ventana_filtro, hold_max):
    ind = indicators(df, n_barras, ventana_vol, umbral_compresion, ventana_filtro, hold_max)

    filtro_tendencia = df["close"] > ind["media_filtro"]
    entradas = (ind["secuencia_comprimida"].astype(bool)) & filtro_tendencia
    entradas = entradas.fillna(False)

    expansion = ind["expansion"].astype(bool).fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_pos = 0

    entradas_vals = entradas.to_numpy()
    expansion_vals = expansion.to_numpy()
    salidas_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            if expansion_vals[i] or barras_en_pos >= hold_max:
                salidas_vals[i] = True
                en_posicion = False
                barras_en_pos = 0
        else:
            if entradas_vals[i]:
                en_posicion = True
                barras_en_pos = 0

    salidas = pd.Series(salidas_vals, index=df.index)

    return entradas, salidas