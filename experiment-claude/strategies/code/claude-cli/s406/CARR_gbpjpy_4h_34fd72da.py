import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "tendencia_larga": (80, 200, "int"),
    "media_corta": (8, 20, "int"),
    "margen_colchon": (0, 60, "float"),
    "hold_max": (4, 12, "int"),
}


def indicators(df, tendencia_larga, media_corta, margen_colchon, hold_max):
    close = df["close"]

    sma_larga = close.rolling(tendencia_larga).mean()
    sma_corta = close.rolling(media_corta).mean()
    umbral_colchon = sma_larga * (1 + margen_colchon / 10000.0)
    dist_a_larga = close - sma_larga
    dist_a_corta = close - sma_corta
    prev_close = close.shift(1)
    prev_prev_close = close.shift(2)
    barra_previa_bajista = (prev_close < prev_prev_close).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["sma_corta"] = sma_corta
    out["umbral_colchon"] = umbral_colchon
    out["dist_a_larga"] = dist_a_larga
    out["dist_a_corta"] = dist_a_corta
    out["barra_previa_bajista"] = barra_previa_bajista
    return out


def generate_signals(df, tendencia_larga, media_corta, margen_colchon, hold_max):
    close = df["close"]

    ind = indicators(df, tendencia_larga, media_corta, margen_colchon, hold_max)
    sma_larga = ind["sma_larga"]
    sma_corta = ind["sma_corta"]
    umbral_colchon = ind["umbral_colchon"]

    prev_close = close.shift(1)
    prev_prev_close = close.shift(2)
    barra_previa_bajista = prev_close < prev_prev_close

    regimen_carry_vigente = close > sma_larga
    retroceso_superficial = (close < sma_corta) & (close > umbral_colchon)

    entradas_cond = regimen_carry_vigente & retroceso_superficial & barra_previa_bajista
    entradas_cond = entradas_cond.fillna(False)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    cond_vals = entradas_cond.values
    close_vals = close.values
    sma_corta_vals = sma_corta.values
    sma_larga_vals = sma_larga.values

    for i in range(n):
        if not en_posicion:
            if cond_vals[i]:
                entradas.iat[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            c = close_vals[i]
            sc = sma_corta_vals[i]
            sl = sma_larga_vals[i]

            arrastre_reanudado = (not math.isnan(sc)) and (c > sc)
            tiempo_agotado = barras_en_posicion >= hold_max
            regimen_roto = (not math.isnan(sl)) and (c < sl)

            if arrastre_reanudado or tiempo_agotado or regimen_roto:
                salidas.iat[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entradas, salidas