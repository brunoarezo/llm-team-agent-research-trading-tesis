import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_donchian": (10, 40, "int"),
    "k_vol": (1.1, 2.5, "float"),
    "n_tendencia": (20, 100, "int"),
    "n_salida": (5, 25, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n_donchian, k_vol, n_tendencia, n_salida, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Máximo de Donchian de las n_donchian barras ANTERIORES a la actual
    # (excluye la barra actual: shift(1) antes de rolling)
    donchian_high = high.shift(1).rolling(window=n_donchian, min_periods=n_donchian).max()

    # Mínimo de Donchian de las n_salida barras anteriores (para la salida trailing)
    donchian_low_exit = low.shift(1).rolling(window=n_salida, min_periods=n_salida).min()

    # Mediana de volumen de tics de las últimas 60 barras cerradas ANTERIORES a la actual
    vol_mediana_60 = volume.shift(1).rolling(window=60, min_periods=60).median()

    # Ratio de actividad de tics respecto a la mediana histórica
    vol_ratio = volume / vol_mediana_60

    # Media móvil de tendencia mayor
    media_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    # Condiciones continuas (para inspección/depuración)
    ruptura_confirmada = close - donchian_high
    exceso_actividad = vol_ratio - k_vol
    distancia_tendencia = close - media_tendencia

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["vol_mediana_60"] = vol_mediana_60
    out["vol_ratio"] = vol_ratio
    out["media_tendencia"] = media_tendencia
    out["ruptura_confirmada"] = ruptura_confirmada
    out["exceso_actividad"] = exceso_actividad
    out["distancia_tendencia"] = distancia_tendencia
    return out


def generate_signals(df, n_donchian, k_vol, n_tendencia, n_salida, hold_max):
    close = df["close"]
    ind = indicators(df, n_donchian, k_vol, n_tendencia, n_salida, hold_max)

    # --- Condiciones de entrada ---
    cond_ruptura = close > ind["donchian_high"]
    cond_actividad = ind["vol_ratio"] > k_vol
    cond_tendencia = close > ind["media_tendencia"]

    entradas_brutas = (cond_ruptura & cond_actividad & cond_tendencia).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    idx = df.index

    donchian_low_exit = ind["donchian_low_exit"]

    for i in range(n):
        if not en_posicion:
            if entradas_brutas.iloc[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salida_trailing = False
            nivel_salida = donchian_low_exit.iloc[i]
            if not pd.isna(nivel_salida) and close.iloc[i] < nivel_salida:
                salida_trailing = True

            salida_tiempo = barras_en_posicion >= hold_max

            if salida_trailing or salida_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits