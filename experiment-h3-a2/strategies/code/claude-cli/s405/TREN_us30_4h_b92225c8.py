import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (60, 250, "int"),
    "ma_corta": (5, 40, "int"),
    "k_desv": (0.5, 3.0, "float"),
    "hold_max": (6, 60, "int"),
}


def indicators(df, ma_larga, ma_corta, k_desv, hold_max):
    close = df["close"]

    sma_larga = close.rolling(ma_larga).mean()
    sma_corta = close.rolling(ma_corta).mean()

    # pendiente de la media larga: comparación contra su valor
    # ma_larga/4 barras atrás
    lag_larga = max(int(ma_larga / 4), 1)
    sma_larga_prev = sma_larga.shift(lag_larga)
    sma_larga_pendiente = sma_larga - sma_larga_prev

    retornos = close.pct_change()
    desv_retornos = retornos.rolling(ma_corta).std()

    banda_inferior = sma_corta - k_desv * desv_retornos * sma_corta

    tendencia_alcista = (close > sma_larga) & (sma_larga_pendiente > 0)
    retroceso = close < banda_inferior
    no_ruptura = close > sma_larga

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["sma_corta"] = sma_corta
    out["sma_larga_pendiente"] = sma_larga_pendiente
    out["desv_retornos"] = desv_retornos
    out["banda_inferior"] = banda_inferior
    out["tendencia_alcista"] = tendencia_alcista.astype(float)
    out["retroceso"] = retroceso.astype(float)
    out["no_ruptura"] = no_ruptura.astype(float)

    return out


def generate_signals(df, ma_larga, ma_corta, k_desv, hold_max):
    ind = indicators(df, ma_larga, ma_corta, k_desv, hold_max)
    close = df["close"]

    tendencia_alcista = ind["tendencia_alcista"] > 0
    retroceso = ind["retroceso"] > 0
    no_ruptura = ind["no_ruptura"] > 0

    entradas_raw = tendencia_alcista & retroceso & no_ruptura
    entradas_raw = entradas_raw.fillna(False)

    cruce_arriba = close > ind["sma_corta"]
    ruptura_larga = close < ind["sma_larga"]

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entradas_raw_vals = entradas_raw.values
    cruce_arriba_vals = cruce_arriba.fillna(False).values
    ruptura_larga_vals = ruptura_larga.fillna(False).values

    entradas_arr = np.zeros(n, dtype=bool)
    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entradas_raw_vals[i]:
                entradas_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salida = cruce_arriba_vals[i] or ruptura_larga_vals[i] or (barras_en_posicion >= hold_max)
            if salida:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entradas = pd.Series(entradas_arr, index=df.index)
    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas