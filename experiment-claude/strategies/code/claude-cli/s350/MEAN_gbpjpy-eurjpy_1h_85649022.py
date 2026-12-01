import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_media": (20, 200, "int"),
    "ventana_larga": (100, 500, "int"),
    "entrada_z": (1.0, 3.0, "float"),
    "salida_z": (0.1, 1.0, "float"),
    "stop_z": (2.5, 5.0, "float"),
}


def _compute(df_a, df_b, ventana_media, ventana_larga, entrada_z, salida_z, stop_z):
    idx = df_a.index.intersection(df_b.index)
    gbpjpy = df_a.loc[idx, "close"]
    eurjpy = df_b.loc[idx, "close"]

    s = np.log(gbpjpy) - np.log(eurjpy)
    sma_media = s.rolling(ventana_media).mean()
    std_media = s.rolling(ventana_media).std()
    sma_larga = s.rolling(ventana_larga).mean()
    std_larga = s.rolling(ventana_larga).std()

    z = (s - sma_media) / std_media
    deriva = (sma_media - sma_larga).abs() / std_larga

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["sma_media"] = sma_media
    out["std_media"] = std_media
    out["sma_larga"] = sma_larga
    out["std_larga"] = std_larga
    out["z"] = z
    out["deriva"] = deriva
    return out


def indicators(df_a, df_b, ventana_media, ventana_larga, entrada_z, salida_z, stop_z):
    return _compute(df_a, df_b, ventana_media, ventana_larga, entrada_z, salida_z, stop_z)


def generate_signals(df_a, df_b, ventana_media, ventana_larga, entrada_z, salida_z, stop_z):
    ind = _compute(df_a, df_b, ventana_media, ventana_larga, entrada_z, salida_z, stop_z)
    z = ind["z"]
    deriva = ind["deriva"]

    valid = z.notna() & deriva.notna()
    deriva_max = 1.0

    regimen_ok = deriva < deriva_max

    # Largo el spread (comprar gbpjpy, vender eurjpy): spread barato
    entradas_largo = valid & regimen_ok & (z < -entrada_z)
    # Salidas de largo: reversión a la media o stop por repricing estructural
    salidas_largo = valid & ((z > -salida_z) | (z < -stop_z))

    # No se define entrada en corto por razón económica explícita (asimetría
    # de flujo: el shock de liquidación de carry empuja el spread hacia abajo,
    # no hacia arriba), por lo que no hay señal de corto en esta estrategia.
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto