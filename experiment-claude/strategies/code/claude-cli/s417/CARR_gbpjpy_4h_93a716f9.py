import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tendencia_barras": (40, 180, "int"),
    "retroceso_barras": (2, 8, "int"),
    "rapida_barras": (5, 25, "int"),
    "hold_max": (8, 40, "int"),
}


def indicators(df, tendencia_barras, retroceso_barras, rapida_barras, hold_max):
    close = df["close"]

    sma_tendencia = close.rolling(window=tendencia_barras, min_periods=tendencia_barras).mean()
    sma_rapida = close.rolling(window=rapida_barras, min_periods=rapida_barras).mean()
    close_retroceso = close.shift(retroceso_barras)

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["sma_tendencia"] = sma_tendencia
    out["sma_rapida"] = sma_rapida
    out["close_retroceso"] = close_retroceso
    out["por_encima_tendencia"] = close > sma_tendencia
    out["por_debajo_rapida"] = close < sma_rapida
    out["retroceso_corto"] = close < close_retroceso

    return out


def generate_signals(df, tendencia_barras, retroceso_barras, rapida_barras, hold_max):
    ind = indicators(df, tendencia_barras, retroceso_barras, rapida_barras, hold_max)

    entries = (
        ind["por_encima_tendencia"]
        & ind["retroceso_corto"]
        & ind["por_debajo_rapida"]
    ).fillna(False)

    close = df["close"]
    sma_tendencia = ind["sma_tendencia"]
    sma_rapida = ind["sma_rapida"]

    objetivo_cumplido = close > sma_rapida
    stop_estructural = close < sma_tendencia

    n = len(df)
    exits = np.zeros(n, dtype=bool)
    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    objetivo_arr = objetivo_cumplido.fillna(False).to_numpy()
    stop_arr = stop_estructural.fillna(False).to_numpy()

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salir = objetivo_arr[i] or stop_arr[i] or (barras_en_posicion >= hold_max)
            if salir:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entries_arr[i]:
                en_posicion = True
                barras_en_posicion = 0

    exits = pd.Series(exits, index=df.index)

    return entries, exits