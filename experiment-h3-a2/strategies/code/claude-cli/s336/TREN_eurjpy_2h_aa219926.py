import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lento": (60, 200, "int"),
    "n_rapido": (10, 40, "int"),
    "max_prof": (0.5, 3.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n_lento, n_rapido, max_prof, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_lenta = close.rolling(n_lento).mean()
    sma_rapida = close.rolling(n_rapido).mean()

    lag = max(int(n_lento / 4), 1)
    sma_lenta_prev = sma_lenta.shift(lag)
    tendencia_alcista = (close > sma_lenta) & (sma_lenta > sma_lenta_prev)

    max_rapido = high.rolling(n_rapido).max()
    retroceso = max_rapido - close

    prev_close = close.shift(1)
    prev_close_shift = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close_shift).abs(),
        (low - prev_close_shift).abs(),
    ], axis=1).max(axis=1)
    atr_rapido = tr.rolling(n_rapido).mean()

    retroceso_atr = retroceso / atr_rapido.replace(0, np.nan)

    retroceso_superficial = (close < sma_rapida) & (close > sma_lenta) & (retroceso_atr <= max_prof)

    out = pd.DataFrame(index=df.index)
    out["sma_lenta"] = sma_lenta
    out["sma_rapida"] = sma_rapida
    out["sma_lenta_prev"] = sma_lenta_prev
    out["tendencia_alcista"] = tendencia_alcista
    out["max_rapido"] = max_rapido
    out["atr_rapido"] = atr_rapido
    out["retroceso_atr"] = retroceso_atr
    out["retroceso_superficial"] = retroceso_superficial
    return out


def generate_signals(df, n_lento, n_rapido, max_prof, hold_max):
    ind = indicators(df, n_lento, n_rapido, max_prof, hold_max)
    close = df["close"]

    entradas = ind["tendencia_alcista"] & ind["retroceso_superficial"]
    entradas = entradas.fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    max_rapido_al_entrar = np.nan
    sma_lenta_vals = ind["sma_lenta"].values
    max_rapido_vals = ind["max_rapido"].values
    close_vals = close.values
    entradas_vals = entradas.values

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            romper_arriba = (not np.isnan(max_rapido_al_entrar)) and close_vals[i] > max_rapido_al_entrar
            romper_estructura = (not np.isnan(sma_lenta_vals[i])) and close_vals[i] < sma_lenta_vals[i]
            tiempo_agotado = barras_en_posicion >= hold_max
            if romper_arriba or romper_estructura or tiempo_agotado:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                max_rapido_al_entrar = np.nan
        else:
            if entradas_vals[i]:
                en_posicion = True
                barras_en_posicion = 0
                max_rapido_al_entrar = max_rapido_vals[i]

    return entradas, salidas