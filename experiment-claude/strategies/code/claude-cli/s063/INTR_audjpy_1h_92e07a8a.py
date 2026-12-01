import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 4, "int"),
    "hora_salida": (6, 12, "int"),
    "tendencia_n": (10, 60, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_n": (7, 28, "int"),
}


def indicators(df, hora_entrada, hora_salida, tendencia_n, stop_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_tendencia = close.rolling(window=tendencia_n, min_periods=tendencia_n).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    hora = df.index.hour
    es_barra_entrada = pd.Series(hora == hora_entrada, index=df.index)
    es_barra_salida = pd.Series(hora == hora_salida, index=df.index)

    tendencia_alcista = close.shift(1) > sma_tendencia.shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["atr"] = atr
    out["es_barra_entrada"] = es_barra_entrada
    out["es_barra_salida"] = es_barra_salida
    out["tendencia_alcista"] = tendencia_alcista
    return out


def generate_signals(df, hora_entrada, hora_salida, tendencia_n, stop_atr, atr_n):
    ind = indicators(df, hora_entrada, hora_salida, tendencia_n, stop_atr, atr_n)

    close = df["close"]
    low = df["low"]

    entradas = ind["es_barra_entrada"] & ind["tendencia_alcista"]
    entradas = entradas.fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    nivel_stop = np.nan

    entradas_arr = entradas.to_numpy()
    salida_horaria_arr = ind["es_barra_salida"].to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = ind["atr"].to_numpy()
    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entradas_arr[i]:
                en_posicion = True
                atr_val = atr_arr[i]
                if np.isnan(atr_val):
                    atr_val = 0.0
                nivel_stop = low_arr[i] - stop_atr * atr_val
        else:
            stop_tocado = low_arr[i] < nivel_stop
            fin_sesion = bool(salida_horaria_arr[i])
            if stop_tocado or fin_sesion:
                salidas_arr[i] = True
                en_posicion = False
                nivel_stop = np.nan

    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas