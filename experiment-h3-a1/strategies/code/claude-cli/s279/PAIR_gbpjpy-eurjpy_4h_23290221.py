import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (100, 600, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.1, 1.5, "float"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida):
    # df_a = gbpjpy, df_b = eurjpy. El cociente aisla la pata de la libra
    # frente al euro, ambos cotizados en yenes.
    ratio = df_a["close"] / df_b["close"]

    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (ratio - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    z_prev = z.shift(1)
    z_giro_arriba = z > z_prev  # z repuntando frente a la barra anterior
    z_giro_abajo = z < z_prev   # z cediendo frente a la barra anterior

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media_ratio"] = media
    out["desv_ratio"] = desv
    out["z"] = z
    out["z_prev"] = z_prev
    out["giro_arriba"] = z_giro_arriba
    out["giro_abajo"] = z_giro_abajo
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida)
    z = ind["z"]
    z_prev = ind["z_prev"]

    valido = z.notna() & z_prev.notna()

    # Largo del spread (comprar gbpjpy / vender eurjpy): dislocación grande
    # y barata, con el giro ya materializado en las barras cerradas
    # (z de la barra actual mayor que el de la barra previa).
    entradas_largo = valido & (z < -z_entrada) & (z > z_prev)

    # Corto del spread (vender gbpjpy / comprar eurjpy): dislocación grande
    # y cara, con giro a la baja ya materializado.
    entradas_corto = valido & (z > z_entrada) & (z < z_prev)

    # Salidas: el spread vuelve a una zona neutral respecto al ancla larga.
    salidas_largo = valido & (z.abs() < z_salida)
    salidas_corto = valido & (z.abs() < z_salida)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    # Exclusividad estricta entre entrada larga y corta en la misma barra.
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto