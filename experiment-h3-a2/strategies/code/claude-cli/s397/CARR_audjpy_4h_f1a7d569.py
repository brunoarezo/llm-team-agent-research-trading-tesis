import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (50, 400, "int"),
    "n_retro": (4, 30, "int"),
    "n_rsi": (5, 25, "int"),
    "rsi_umbral": (15.0, 45.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_tendencia, n_retro, n_rsi, rsi_umbral, hold_max):
    close = df["close"]

    sma_tendencia = close.rolling(n_tendencia, min_periods=n_tendencia).mean()

    rolling_min_retro = close.rolling(n_retro, min_periods=n_retro).min()
    rolling_max_retro = close.rolling(n_retro, min_periods=n_retro).max()

    delta = close.diff()
    ganancia = delta.clip(lower=0.0)
    perdida = (-delta).clip(lower=0.0)
    media_ganancia = ganancia.ewm(alpha=1.0 / n_rsi, min_periods=n_rsi, adjust=False).mean()
    media_perdida = perdida.ewm(alpha=1.0 / n_rsi, min_periods=n_rsi, adjust=False).mean()
    rs = media_ganancia / media_perdida.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(media_perdida != 0.0, 100.0)

    regimen_alcista = (close > sma_tendencia).astype(float)
    es_minimo_retro = (close <= rolling_min_retro).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["rolling_min_retro"] = rolling_min_retro
    out["rolling_max_retro"] = rolling_max_retro
    out["rsi"] = rsi
    out["regimen_alcista"] = regimen_alcista
    out["es_minimo_retro"] = es_minimo_retro
    out["rsi_umbral"] = float(rsi_umbral)
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df, n_tendencia, n_retro, n_rsi, rsi_umbral, hold_max):
    ind = indicators(df, n_tendencia, n_retro, n_rsi, rsi_umbral, hold_max)
    close = df["close"]

    regimen_ok = close > ind["sma_tendencia"]
    retroceso_minimo = close <= ind["rolling_min_retro"]
    rsi_bajo = ind["rsi"] < rsi_umbral

    valido = ind["sma_tendencia"].notna() & ind["rolling_min_retro"].notna() & ind["rsi"].notna()

    entradas = regimen_ok & (retroceso_minimo | rsi_bajo) & valido
    entradas = entradas.fillna(False)

    salida_recuperacion = close >= ind["rolling_max_retro"]
    salida_regimen_roto = close < ind["sma_tendencia"]

    n = len(df)
    salidas = np.zeros(n, dtype=bool)
    en_posicion = False
    barras_en_posicion = 0
    entradas_arr = entradas.to_numpy()
    salida_rec_arr = salida_recuperacion.fillna(False).to_numpy()
    salida_reg_arr = salida_regimen_roto.fillna(False).to_numpy()

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if salida_rec_arr[i] or salida_reg_arr[i] or barras_en_posicion >= hold_max:
                salidas[i] = True
                en_posicion = False
                barras_en_posicion = 0
        if not en_posicion and entradas_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    salidas = pd.Series(salidas, index=df.index)

    return entradas, salidas