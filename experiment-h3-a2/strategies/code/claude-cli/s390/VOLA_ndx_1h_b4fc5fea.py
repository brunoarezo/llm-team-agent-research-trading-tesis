import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (5, 30, "int"),
    "mult_rango": (1.2, 3.0, "float"),
    "reabsorcion": (0.4, 0.9, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, ventana, mult_rango, reabsorcion, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rango = high - low
    rango_medio_prev = rango.shift(1).rolling(window=ventana, min_periods=ventana).mean()

    rango_ratio = rango / rango_medio_prev

    rango_seguro = rango.replace(0, np.nan)
    pos_cierre = (close - low) / rango_seguro

    es_bajista = (close < open_).astype(float)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_medio_prev"] = rango_medio_prev
    out["rango_ratio"] = rango_ratio
    out["pos_cierre"] = pos_cierre
    out["es_bajista"] = es_bajista
    return out


def generate_signals(df, ventana, mult_rango, reabsorcion, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, ventana, mult_rango, reabsorcion, hold_max)

    rango_extremo = ind["rango_ratio"] > mult_rango
    es_bajista = close < open_
    reabsorbido = ind["pos_cierre"] > reabsorcion

    señal = rango_extremo & es_bajista & reabsorbido
    señal = señal.fillna(False)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    signal_high = np.nan
    signal_low = np.nan

    señal_arr = señal.values
    close_arr = close.values
    high_arr = high.values
    low_arr = low.values

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salida = False
            if close_arr[i] > signal_high:
                salida = True
            elif close_arr[i] < signal_low:
                salida = True
            elif barras_en_posicion >= hold_max:
                salida = True

            if salida:
                salidas.iloc[i] = True
                en_posicion = False
                signal_high = np.nan
                signal_low = np.nan
                barras_en_posicion = 0
        else:
            if señal_arr[i]:
                entradas.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
                signal_high = high_arr[i]
                signal_low = low_arr[i]

    return entradas, salidas