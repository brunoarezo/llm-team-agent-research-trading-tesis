import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_slow": (50, 150, "int"),
    "ma_fast": (10, 40, "int"),
    "slope_n": (5, 30, "int"),
    "exit_n": (5, 30, "int"),
    "hold_max": (20, 120, "int"),
}


def indicators(df, ma_slow, ma_fast, slope_n, exit_n, hold_max):
    close = df["close"]
    high = df["high"]

    media_lenta = close.rolling(ma_slow).mean()
    media_rapida = close.rolling(ma_fast).mean()

    # Pendiente de la media lenta: diferencia respecto a slope_n barras atrás
    # (no usa información futura, solo pasado).
    pendiente_lenta = media_lenta.diff(slope_n)

    # Máximo de las exit_n barras PREVIAS a la actual (shift(1) evita mirar
    # la propia barra en curso al medir la ruptura).
    maximo_previo = high.rolling(exit_n).max().shift(1)

    out = pd.DataFrame(
        {
            "media_lenta": media_lenta,
            "media_rapida": media_rapida,
            "pendiente_lenta": pendiente_lenta,
            "maximo_previo": maximo_previo,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_slow, ma_fast, slope_n, exit_n, hold_max):
    close = df["close"]
    ind = indicators(df, ma_slow, ma_fast, slope_n, exit_n, hold_max)

    media_lenta = ind["media_lenta"]
    media_rapida = ind["media_rapida"]
    pendiente_lenta = ind["pendiente_lenta"]
    maximo_previo = ind["maximo_previo"]

    cond_tendencia = (pendiente_lenta > 0) & (close > media_lenta)
    cond_retroceso = close < media_rapida
    cond_entrada = cond_tendencia & cond_retroceso

    cond_ruptura = close > media_rapida
    cond_nuevo_max = close > maximo_previo
    cond_salida_estructura = cond_ruptura & cond_nuevo_max

    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entrada_arr = cond_entrada.to_numpy()
    salida_estructura_arr = cond_salida_estructura.to_numpy()

    for i in range(len(df)):
        if en_posicion:
            barras_en_posicion += 1
            if bool(salida_estructura_arr[i]) or barras_en_posicion >= hold_max:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if bool(entrada_arr[i]):
                entradas.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0

    return entradas, salidas