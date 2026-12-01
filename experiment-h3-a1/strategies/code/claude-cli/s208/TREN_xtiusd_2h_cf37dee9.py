import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (10, 60, "int"),
    "k_vol": (0.8, 2.5, "float"),
    "salida_n": (5, 30, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, canal_n, k_vol, salida_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    # Máximo de los `canal_n` cierres previos, excluyendo la barra actual.
    canal_max = close.shift(1).rolling(window=canal_n, min_periods=canal_n).max()

    # Media de volumen de las últimas `canal_n` barras, excluyendo la actual.
    vol_media = volume.shift(1).rolling(window=canal_n, min_periods=canal_n).mean()
    vol_umbral = vol_media * k_vol

    # Mínimo de los `salida_n` cierres previos, excluyendo la barra actual.
    canal_min_salida = close.shift(1).rolling(window=salida_n, min_periods=salida_n).min()

    ratio_vol = volume / vol_media

    out = pd.DataFrame(
        {
            "canal_max": canal_max,
            "vol_media": vol_media,
            "vol_umbral": vol_umbral,
            "ratio_vol": ratio_vol,
            "canal_min_salida": canal_min_salida,
        },
        index=df.index,
    )
    return out


def generate_signals(df, canal_n, k_vol, salida_n, hold_max):
    close = df["close"]
    volume = df["volume"]
    n = len(df)

    ind = indicators(df, canal_n, k_vol, salida_n, hold_max)

    ruptura = close > ind["canal_max"]
    actividad = volume > ind["vol_umbral"]

    entradas_raw = (ruptura & actividad).fillna(False)

    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    close_vals = close.values
    canal_min_vals = ind["canal_min_salida"].values
    entradas_raw_vals = entradas_raw.values

    for i in range(n):
        if not en_posicion:
            if entradas_raw_vals[i]:
                entradas.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salida_canal = (
                not np.isnan(canal_min_vals[i]) and close_vals[i] < canal_min_vals[i]
            )
            salida_tiempo = barras_en_posicion >= hold_max
            if salida_canal or salida_tiempo:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entradas, salidas