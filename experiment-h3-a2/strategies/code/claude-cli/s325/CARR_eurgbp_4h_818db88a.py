import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_regimen": (30, 120, "int"),
    "n_pendiente": (5, 40, "int"),
    "n_corta": (5, 25, "int"),
    "rsi_umbral": (30.0, 55.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_regimen, n_pendiente, n_corta, rsi_umbral, hold_max):
    close = df["close"]

    sma_regimen = close.rolling(n_regimen).mean()
    sma_regimen_prev = sma_regimen.shift(n_pendiente)
    sma_corta = close.rolling(n_corta).mean()

    delta = close.diff()
    ganancia = delta.clip(lower=0.0)
    perdida = (-delta).clip(lower=0.0)
    media_ganancia = ganancia.rolling(14).mean()
    media_perdida = perdida.rolling(14).mean()
    rs = media_ganancia / media_perdida.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.fillna(50.0)

    pendiente = sma_regimen - sma_regimen_prev
    regimen_alcista = (close > sma_regimen) & (pendiente > 0.0)
    retroceso = (close < sma_corta) | (rsi < rsi_umbral)

    out = pd.DataFrame(index=df.index)
    out["sma_regimen"] = sma_regimen
    out["sma_regimen_prev"] = sma_regimen_prev
    out["pendiente"] = pendiente
    out["sma_corta"] = sma_corta
    out["rsi"] = rsi
    out["regimen_alcista"] = regimen_alcista.astype(float)
    out["retroceso"] = retroceso.astype(float)
    return out


def generate_signals(df, n_regimen, n_pendiente, n_corta, rsi_umbral, hold_max):
    close = df["close"]

    sma_regimen = close.rolling(n_regimen).mean()
    sma_regimen_prev = sma_regimen.shift(n_pendiente)
    sma_corta = close.rolling(n_corta).mean()

    delta = close.diff()
    ganancia = delta.clip(lower=0.0)
    perdida = (-delta).clip(lower=0.0)
    media_ganancia = ganancia.rolling(14).mean()
    media_perdida = perdida.rolling(14).mean()
    rs = media_ganancia / media_perdida.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.fillna(50.0)

    pendiente = sma_regimen - sma_regimen_prev
    regimen_alcista = (close > sma_regimen) & (pendiente > 0.0)
    retroceso = (close < sma_corta) | (rsi < rsi_umbral)

    entradas_raw = regimen_alcista & retroceso
    ruptura_regimen = close < sma_regimen
    resolucion_retroceso = close > sma_corta

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entradas_raw_arr = entradas_raw.to_numpy()
    ruptura_arr = ruptura_regimen.to_numpy()
    resolucion_arr = resolucion_retroceso.to_numpy()
    valid = ~(sma_regimen.isna() | sma_regimen_prev.isna() | sma_corta.isna())
    valid_arr = valid.to_numpy()

    for i in range(n):
        if not en_posicion:
            if valid_arr[i] and entradas_raw_arr[i]:
                entradas.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = bool(resolucion_arr[i]) or bool(ruptura_arr[i]) or (barras_en_posicion >= hold_max)
            if salir:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entradas, salidas