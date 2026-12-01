import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_larga": (120, 400, "int"),
    "ventana_corta": (5, 40, "int"),
    "k_contencion": (0.5, 3.0, "float"),
    "banda_salida": (0.0, 1.0, "float"),
}


def indicators(df_a, df_b, ventana_larga, ventana_corta, k_contencion, banda_salida):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    s = np.log(close_a) - np.log(close_b)

    media_larga = s.rolling(ventana_larga, min_periods=ventana_larga).mean()
    media_corta = s.rolling(ventana_corta, min_periods=ventana_corta).mean()
    desvest_larga = s.rolling(ventana_larga, min_periods=ventana_larga).std()

    retroceso = s - media_corta
    estructura = s - media_larga

    # distancia de contencion: cuanto puede retroceder sin romper estructura
    limite_contencion_abajo = -k_contencion * desvest_larga
    limite_contencion_arriba = k_contencion * desvest_larga

    # bandas de salida (reentrada en la media corta, con holgura ajustable)
    salida_banda_larga = media_corta + banda_salida * desvest_larga
    salida_banda_corta = media_corta - banda_salida * desvest_larga

    out = pd.DataFrame(index=idx)
    out["s"] = s
    out["media_larga"] = media_larga
    out["media_corta"] = media_corta
    out["desvest_larga"] = desvest_larga
    out["retroceso"] = retroceso
    out["estructura"] = estructura
    out["limite_contencion_abajo"] = limite_contencion_abajo
    out["limite_contencion_arriba"] = limite_contencion_arriba
    out["salida_banda_larga"] = salida_banda_larga
    out["salida_banda_corta"] = salida_banda_corta
    return out


def generate_signals(df_a, df_b, ventana_larga, ventana_corta, k_contencion, banda_salida):
    ind = indicators(df_a, df_b, ventana_larga, ventana_corta, k_contencion, banda_salida)

    s = ind["s"]
    media_larga = ind["media_larga"]
    media_corta = ind["media_corta"]
    retroceso = ind["retroceso"]

    estructura_alcista = s > media_larga
    estructura_bajista = s < media_larga

    retroceso_bajo_media_corta = s < media_corta
    retroceso_sobre_media_corta = s > media_corta

    contenido_abajo = retroceso > ind["limite_contencion_abajo"]
    contenido_arriba = retroceso < ind["limite_contencion_arriba"]

    entradas_largo = (
        estructura_alcista
        & retroceso_bajo_media_corta
        & contenido_abajo
    ).fillna(False)

    entradas_corto = (
        estructura_bajista
        & retroceso_sobre_media_corta
        & contenido_arriba
    ).fillna(False)

    # exclusividad: si ambas se dieran por construccion inconsistente, se priorizan segun estructura
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_largo = (
        (s > ind["salida_banda_larga"]) | (s < media_larga)
    ).fillna(False)

    salidas_corto = (
        (s < ind["salida_banda_corta"]) | (s > media_larga)
    ).fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto