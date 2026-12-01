import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_corta": (5, 20, "int"),
    "vol_larga": (30, 100, "int"),
    "mult_pico": (1.5, 3.5, "float"),
    "lookback_pico": (2, 10, "int"),
    "hold_barras": (4, 25, "int"),
}


def indicators(df, vol_corta, vol_larga, mult_pico, lookback_pico, hold_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = (high - low)

    rango_corto = rango.rolling(vol_corta).mean()
    rango_largo_media = rango.rolling(vol_larga).mean()

    ratio = rango_corto / rango_largo_media

    # Pico de rango: en algún momento dentro de lookback_pico barras previas
    # (sin incluir la barra actual), el ratio superó mult_pico.
    pico_reciente = (ratio.shift(1) >= mult_pico).rolling(lookback_pico).max().fillna(0).astype(bool)

    colapso_actual = ratio < 1.0

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_corto"] = rango_corto
    out["rango_largo_media"] = rango_largo_media
    out["ratio"] = ratio
    out["pico_reciente"] = pico_reciente.astype(float)
    out["colapso_actual"] = colapso_actual.astype(float)
    return out


def generate_signals(df, vol_corta, vol_larga, mult_pico, lookback_pico, hold_barras):
    ind = indicators(df, vol_corta, vol_larga, mult_pico, lookback_pico, hold_barras)

    close = df["close"]
    close_sube = close > close.shift(1)

    entradas = (
        ind["pico_reciente"].astype(bool)
        & ind["colapso_actual"].astype(bool)
        & close_sube
    ).fillna(False)

    # Salida por reaparición del shock de volatilidad (ratio vuelve a superar mult_pico)
    shock_vuelve = (ind["ratio"] >= mult_pico).fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)
    en_posicion = False
    barras_en_posicion = 0

    entradas_arr = entradas.to_numpy()
    shock_arr = shock_vuelve.to_numpy()
    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if barras_en_posicion >= hold_barras or shock_arr[i]:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue

        if not en_posicion and entradas_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas