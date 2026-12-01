import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_compresion": (6, 30, "int"),
    "mult_vol": (1.0, 2.5, "float"),
    "n_salida": (3, 15, "int"),
    "hold_max": (5, 30, "int"),
}


def indicators(df, n_compresion, mult_vol, n_salida, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high - low

    # Rango de la barra anterior (no usa info futura)
    rango_prev = rango.shift(1)

    # Compresion: el rango de la barra anterior es el minimo de las ultimas
    # n_compresion barras (ventana que termina en la barra anterior, por eso
    # el shift(1) aplicado antes del rolling).
    rango_min_compresion = rango_prev.rolling(n_compresion, min_periods=n_compresion).min()
    es_compresion = rango_prev <= rango_min_compresion

    # Nivel de ruptura: maximo de las ultimas n_compresion barras SIN incluir
    # la barra actual (shift(1) antes del rolling evita usar el propio high
    # de la barra de ruptura, que es lo que impedia que la senal disparara).
    max_ruptura = high.shift(1).rolling(n_compresion, min_periods=n_compresion).max()

    # Mediana de tics (volumen) de las ultimas n_compresion barras, tambien
    # excluyendo la barra actual.
    vol_mediana = volume.shift(1).rolling(n_compresion, min_periods=n_compresion).median()
    vol_actual = volume

    # Nivel de salida: minimo de las ultimas n_salida barras sin incluir la
    # barra actual.
    min_salida = low.shift(1).rolling(n_salida, min_periods=n_salida).min()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_prev"] = rango_prev
    out["rango_min_compresion"] = rango_min_compresion
    out["es_compresion"] = es_compresion.astype(float)
    out["max_ruptura"] = max_ruptura
    out["vol_mediana"] = vol_mediana
    out["vol_actual"] = vol_actual
    out["ratio_vol"] = vol_actual / vol_mediana
    out["min_salida"] = min_salida
    out["close"] = close
    # hold_max no genera una serie continua propia (es un contador de barras),
    # se usa directamente en generate_signals para la salida por tiempo.
    out["hold_max"] = float(hold_max)

    return out


def generate_signals(df, n_compresion, mult_vol, n_salida, hold_max):
    ind = indicators(df, n_compresion, mult_vol, n_salida, hold_max)

    close = df["close"]

    condicion_compresion = ind["es_compresion"].fillna(0).astype(bool)
    condicion_ruptura = close > ind["max_ruptura"]
    condicion_volumen = ind["ratio_vol"] >= mult_vol

    entradas_raw = (condicion_compresion & condicion_ruptura & condicion_volumen).fillna(False)

    salida_rango = (close < ind["min_salida"]).fillna(False)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entradas_raw_vals = entradas_raw.values
    salida_rango_vals = salida_rango.values

    entradas_vals = entradas.values.copy()
    salidas_vals = salidas.values.copy()

    for i in range(n):
        if not en_posicion:
            if entradas_raw_vals[i]:
                entradas_vals[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_rango = salida_rango_vals[i]
            salir_por_tiempo = barras_en_posicion >= hold_max
            if salir_por_rango or salir_por_tiempo:
                salidas_vals[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entradas = pd.Series(entradas_vals, index=df.index)
    salidas = pd.Series(salidas_vals, index=df.index)

    return entradas, salidas