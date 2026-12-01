import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (100, 300, "int"),
    "ma_corta": (10, 50, "int"),
    "k": (0.5, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_larga, ma_corta, k, hold_max):
    close = df["close"]

    sma_larga = close.rolling(window=ma_larga, min_periods=ma_larga).mean()
    sma_corta = close.rolling(window=ma_corta, min_periods=ma_corta).mean()

    ret = close.pct_change()
    std_ret = ret.rolling(window=ma_corta, min_periods=ma_corta).std()

    banda_inferior = sma_corta * (1 - k * std_ret)

    tendencia_alcista = close > sma_larga
    toque_banda = df["low"] <= banda_inferior
    rechazo = close > df["low"]

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["sma_corta"] = sma_corta
    out["std_ret"] = std_ret
    out["banda_inferior"] = banda_inferior
    out["tendencia_alcista"] = tendencia_alcista
    out["toque_banda"] = toque_banda
    out["rechazo"] = rechazo

    return out


def generate_signals(df, ma_larga, ma_corta, k, hold_max):
    ind = indicators(df, ma_larga, ma_corta, k, hold_max)

    entradas = (
        ind["tendencia_alcista"]
        & ind["toque_banda"]
        & ind["rechazo"]
    ).fillna(False)

    salida_por_media = (df["close"] > ind["sma_corta"]).fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entradas_arr = entradas.to_numpy()
    salida_media_arr = salida_por_media.to_numpy()
    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if salida_media_arr[i] or barras_en_posicion >= hold_max:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entradas_arr[i]:
                en_posicion = True
                barras_en_posicion = 0

    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas