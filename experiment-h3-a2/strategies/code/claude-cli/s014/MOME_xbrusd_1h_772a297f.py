import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 60, "int"),
    "k_rango": (1.0, 3.0, "float"),
    "pos_cierre": (0.6, 0.95, "float"),
    "h_barras": (2, 24, "int"),
}


def indicators(df, n, k_rango, pos_cierre, h_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high - low
    rango_prev = rango.shift(1)
    volumen_prev = volume.shift(1)

    mediana_rango = rango_prev.rolling(window=n, min_periods=n).median()
    mediana_volumen = volumen_prev.rolling(window=n, min_periods=n).median()

    denom = (high - low).replace(0, np.nan)
    posicion_cierre = (close - low) / denom

    ratio_rango = rango / mediana_rango
    ratio_volumen = volume / mediana_volumen

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["mediana_rango"] = mediana_rango
    out["ratio_rango"] = ratio_rango
    out["mediana_volumen"] = mediana_volumen
    out["ratio_volumen"] = ratio_volumen
    out["posicion_cierre"] = posicion_cierre
    return out


def generate_signals(df, n, k_rango, pos_cierre, h_barras):
    ind = indicators(df, n, k_rango, pos_cierre, h_barras)

    condicion_cierre = ind["posicion_cierre"] >= pos_cierre
    condicion_rango = ind["ratio_rango"] >= k_rango
    condicion_volumen = ind["ratio_volumen"] >= 1.0

    entradas = (condicion_cierre & condicion_rango & condicion_volumen).fillna(False)

    low_senal = df["low"].where(entradas).ffill()

    barras_desde_entrada = pd.Series(np.nan, index=df.index)
    contador = np.nan
    contadores = []
    for es_entrada in entradas:
        if es_entrada:
            contador = 0
        elif not np.isnan(contador):
            contador += 1
        contadores.append(contador)
    barras_desde_entrada = pd.Series(contadores, index=df.index)

    salida_tiempo = barras_desde_entrada >= h_barras
    salida_stop = df["close"] < low_senal

    salidas = (salida_tiempo | salida_stop).fillna(False)
    salidas = salidas & low_senal.notna()

    return entradas, salidas