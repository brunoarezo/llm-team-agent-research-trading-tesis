import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_rango": (1.2, 3.0, "float"),
    "tercio": (0.2, 0.5, "float"),
    "ma_n": (10, 60, "int"),
    "vol_lookback": (10, 40, "int"),
    "hold_max": (3, 15, "int"),
}


def indicators(df, k_rango, tercio, ma_n, vol_lookback, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rango = high - low
    rango_medio = rango.rolling(vol_lookback).mean()

    bajista = close < open_
    rango_expandido = rango > (k_rango * rango_medio)

    pos_en_rango = np.where(rango > 0, (close - low) / rango, np.nan)
    pos_en_rango = pd.Series(pos_en_rango, index=df.index)
    cierre_tercio_inferior = pos_en_rango <= tercio

    barra_capitulacion = bajista & rango_expandido & cierre_tercio_inferior

    media_close = close.rolling(ma_n).mean()

    punto_medio_rango = low + rango / 2.0

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_medio"] = rango_medio
    out["pos_en_rango"] = pos_en_rango
    out["barra_capitulacion"] = barra_capitulacion.astype(float)
    out["media_close"] = media_close
    out["punto_medio_rango"] = punto_medio_rango
    out["low_prev"] = low.shift(1)
    out["high_prev"] = high.shift(1)

    return out


def generate_signals(df, k_rango, tercio, ma_n, vol_lookback, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, k_rango, tercio, ma_n, vol_lookback, hold_max)

    capitulacion_prev = ind["barra_capitulacion"].shift(1) == 1.0
    low_prev = low.shift(1)
    media_close_actual = ind["media_close"]

    sin_continuacion = low > low_prev
    dentro_rango_prev = close > low_prev
    debajo_media = close < media_close_actual

    entradas = (
        capitulacion_prev
        & sin_continuacion
        & dentro_rango_prev
        & debajo_media
    ).fillna(False)

    n = len(df)
    entradas_arr = entradas.to_numpy()
    close_arr = close.to_numpy()

    punto_medio_capitulacion_prev = ind["punto_medio_rango"].shift(1).to_numpy()

    salidas_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0
    objetivo_salida = np.nan

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            alcanzo_objetivo = (not np.isnan(objetivo_salida)) and (close_arr[i] > objetivo_salida)
            if alcanzo_objetivo or barras_en_posicion >= hold_max:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                objetivo_salida = np.nan
                continue

        if (not en_posicion) and entradas_arr[i]:
            en_posicion = True
            barras_en_posicion = 0
            objetivo_salida = punto_medio_capitulacion_prev[i]

    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas