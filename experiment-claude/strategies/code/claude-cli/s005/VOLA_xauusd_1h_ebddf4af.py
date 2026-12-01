import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "rango_periodo": (10, 35, "int"),
    "compresion_lookback": (500, 3000, "int"),
    "compresion_percentil": (10.0, 40.0, "float"),
    "vol_multiplicador": (1.1, 2.5, "float"),
    "salida_periodo": (5, 20, "int"),
}


def indicators(df, rango_periodo, compresion_lookback, compresion_percentil, vol_multiplicador, salida_periodo):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango_max = high.rolling(rango_periodo).max()
    rango_min = low.rolling(rango_periodo).min()
    rango_norm = (rango_max - rango_min) / close

    umbral_compresion = rango_norm.rolling(compresion_lookback, min_periods=rango_periodo).quantile(
        compresion_percentil / 100.0
    )

    ruptura_nivel = high.rolling(rango_periodo).max().shift(1)

    vol_media = volume.rolling(rango_periodo).mean()
    vol_ratio = volume / vol_media

    salida_min = low.rolling(salida_periodo).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["rango_norm"] = rango_norm
    out["umbral_compresion"] = umbral_compresion
    out["ruptura_nivel"] = ruptura_nivel
    out["vol_ratio"] = vol_ratio
    out["salida_min"] = salida_min
    return out


def generate_signals(df, rango_periodo, compresion_lookback, compresion_percentil, vol_multiplicador, salida_periodo):
    ind = indicators(df, rango_periodo, compresion_lookback, compresion_percentil, vol_multiplicador, salida_periodo)

    compresion_activa = ind["rango_norm"] < ind["umbral_compresion"]
    ruptura_alcista = df["close"] > ind["ruptura_nivel"]
    confirmacion_volumen = ind["vol_ratio"] > vol_multiplicador

    entries = (compresion_activa & ruptura_alcista & confirmacion_volumen).fillna(False)

    salida_por_minimo = df["close"] < ind["salida_min"]

    barras_desde_entrada = pd.Series(np.nan, index=df.index)
    ultimo_indice_entrada = None
    posiciones = np.arange(len(df))
    idx_entradas = np.where(entries.values)[0]

    conteo = np.full(len(df), -1, dtype=int)
    proxima_entrada = -1
    puntero = 0
    for i in range(len(df)):
        if entries.values[i]:
            proxima_entrada = i
        if proxima_entrada >= 0:
            conteo[i] = i - proxima_entrada

    salida_por_tiempo = pd.Series(conteo, index=df.index) >= 24

    exits = (salida_por_minimo | salida_por_tiempo).fillna(False)

    return entries, exits