import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_vol": (48, 400, "int"),
    "k_sigma": (1.5, 4.0, "float"),
    "frac_cierre": (0.1, 0.5, "float"),
    "mult_act": (1.1, 2.5, "float"),
    "hold_max": (3, 16, "int"),
}


def indicators(df, ventana_vol, k_sigma, frac_cierre, mult_act, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret1 = close / close.shift(1) - 1

    # sigma calculada sobre ventana_vol barras pasadas, desplazada una barra
    # para no usar informacion de la barra actual
    sigma = ret1.rolling(ventana_vol, min_periods=ventana_vol).std().shift(1)

    # volumen medio de las ventana_vol barras previas (sin incluir la actual)
    vol_media = volume.rolling(ventana_vol, min_periods=ventana_vol).mean().shift(1)

    rango = (high - low).replace(0, np.nan)
    agotamiento = (close - low) / rango

    umbral_caida = -k_sigma * sigma
    ratio_volumen = volume / vol_media

    out = pd.DataFrame(index=df.index)
    out["ret1"] = ret1
    out["sigma"] = sigma
    out["umbral_caida"] = umbral_caida
    out["agotamiento"] = agotamiento
    out["vol_media"] = vol_media
    out["ratio_volumen"] = ratio_volumen
    return out


def generate_signals(df, ventana_vol, k_sigma, frac_cierre, mult_act, hold_max):
    close = df["close"]
    ind = indicators(df, ventana_vol, k_sigma, frac_cierre, mult_act, hold_max)

    caida_fuerte = ind["ret1"] < ind["umbral_caida"]
    agotamiento_ok = ind["agotamiento"] > frac_cierre
    volumen_explosivo = ind["ratio_volumen"] > mult_act

    condicion_entrada = caida_fuerte & agotamiento_ok & volumen_explosivo
    condicion_entrada = condicion_entrada.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    cond_vals = condicion_entrada.values

    en_posicion = False
    barras_en_posicion = 0
    precio_referencia = np.nan  # cierre de la barra previa a la de entrada

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salida_objetivo = (not np.isnan(precio_referencia)) and (close_vals[i] > precio_referencia)
            salida_tiempo = barras_en_posicion >= hold_max
            if salida_objetivo or salida_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                precio_referencia = np.nan
            continue

        if cond_vals[i] and i >= 1:
            entries.iloc[i] = True
            precio_referencia = close_vals[i - 1]
            en_posicion = True
            barras_en_posicion = 0

    return entries, exits