import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (40, 160, "int"),
    "ma_rapida": (5, 40, "int"),
    "pendiente_n": (3, 20, "int"),
    "barras_fallo": (2, 10, "int"),
}


def indicators(df, ma_larga, ma_rapida, pendiente_n, barras_fallo):
    close = df["close"]

    sma_larga = close.rolling(ma_larga).mean()
    sma_rapida = close.rolling(ma_rapida).mean()

    # Pendiente de la media rápida: variación media por barra en las
    # últimas pendiente_n barras. Solo usa información pasada (shift positivo).
    pendiente_rapida = (sma_rapida - sma_rapida.shift(pendiente_n)) / pendiente_n

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["sma_rapida"] = sma_rapida
    out["pendiente_rapida"] = pendiente_rapida
    out["barras_fallo_param"] = barras_fallo  # expuesto solo por trazabilidad
    return out


def generate_signals(df, ma_larga, ma_rapida, pendiente_n, barras_fallo):
    ind = indicators(df, ma_larga, ma_rapida, pendiente_n, barras_fallo)

    close = df["close"]
    sma_larga = ind["sma_larga"]
    sma_rapida = ind["sma_rapida"]
    pendiente_rapida = ind["pendiente_rapida"]

    # --- Entrada ---
    # Tendencia multi-semana confirmada: precio sobre la media larga,
    # media rápida sobre la media larga, y la media rápida con pendiente
    # positiva (impulso de carry aún vivo).
    condicion_larga = (
        (close > sma_larga)
        & (sma_rapida > sma_larga)
        & (pendiente_rapida > 0)
    ).fillna(False)

    # Solo disparo en el flanco de subida (falso -> verdadero), sobre barras cerradas.
    condicion_previa = condicion_larga.shift(1).fillna(False)
    entries = condicion_larga & (~condicion_previa)

    # --- Salida 1: cruce bajista de medias ---
    cruce_bajista = (
        (sma_rapida < sma_larga) & (sma_rapida.shift(1) >= sma_larga.shift(1))
    ).fillna(False)

    # --- Salida 2: fallo de impulso ---
    # La pendiente de la media rápida lleva barras_fallo barras consecutivas
    # en negativo (se agota el impulso de tendencia, sin esperar al cruce).
    pendiente_negativa = (pendiente_rapida < 0).fillna(False)
    fallo_impulso = (
        pendiente_negativa.rolling(barras_fallo).sum() >= barras_fallo
    ).fillna(False)

    exits = (cruce_bajista | fallo_impulso).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits