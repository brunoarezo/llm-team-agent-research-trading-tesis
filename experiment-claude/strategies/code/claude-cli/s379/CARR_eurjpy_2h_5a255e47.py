import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_tendencia": (50, 300, "int"),
    "retroceso_bars": (3, 20, "int"),
    "salida_bars": (3, 20, "int"),
    "hold_max": (20, 200, "int"),
}


def indicators(df, ventana_tendencia, retroceso_bars, salida_bars, hold_max):
    close = df["close"]

    media_tendencia = close.rolling(window=ventana_tendencia, min_periods=ventana_tendencia).mean()
    close_pasado = close.shift(retroceso_bars)
    max_salida = close.shift(1).rolling(window=salida_bars, min_periods=salida_bars).max()

    out = pd.DataFrame(index=df.index)
    out["media_tendencia"] = media_tendencia
    out["close_pasado_retroceso"] = close_pasado
    out["max_salida_previo"] = max_salida
    out["por_encima_tendencia"] = (close > media_tendencia).astype(float)
    out["retroceso_menor"] = (close < close_pasado).astype(float)

    return out


def generate_signals(df, ventana_tendencia, retroceso_bars, salida_bars, hold_max):
    close = df["close"]

    ind = indicators(df, ventana_tendencia, retroceso_bars, salida_bars, hold_max)

    por_encima_tendencia = close > ind["media_tendencia"]
    retroceso_menor = close < ind["close_pasado_retroceso"]

    entradas = (por_encima_tendencia & retroceso_menor).fillna(False)

    fin_regimen = (close < ind["media_tendencia"]).fillna(False)
    ruptura_salida = (close > ind["max_salida_previo"]).fillna(False)

    salidas = (fin_regimen | ruptura_salida).copy()

    # Salida forzosa tras hold_max barras en posición, sin usar información futura.
    n = len(df)
    en_posicion = False
    barras_en_posicion = 0
    salidas_arr = salidas.to_numpy().copy()
    entradas_arr = entradas.to_numpy()

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if barras_en_posicion >= hold_max:
                salidas_arr[i] = True

        if salidas_arr[i] and en_posicion:
            en_posicion = False
            barras_en_posicion = 0

        if entradas_arr[i] and not en_posicion:
            en_posicion = True
            barras_en_posicion = 0

    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas