import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_rapida": (10, 30, "int"),
    "ma_lenta": (60, 200, "int"),
    "flush_barras": (3, 12, "int"),
    "flush_atr": (1.0, 3.0, "float"),
    "hold_barras": (8, 40, "int"),
}


def indicators(df, ma_rapida, ma_lenta, flush_barras, flush_atr, hold_barras):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_rapida = close.rolling(ma_rapida).mean()
    sma_lenta = close.rolling(ma_lenta).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(ma_rapida).mean()

    max_reciente = high.rolling(flush_barras).max()
    min_posterior = low.rolling(flush_barras).min()
    retroceso = max_reciente - min_posterior

    cierre_max_reciente = close.rolling(flush_barras).max()
    nivel_recuperacion = cierre_max_reciente - retroceso

    tendencia_alcista = (close > sma_lenta) & (sma_rapida > sma_lenta)
    barrido_superficial = (retroceso >= 0.5 * atr) & (retroceso <= flush_atr * atr)
    recupero_nivel = close > nivel_recuperacion

    out = pd.DataFrame(index=df.index)
    out["sma_rapida"] = sma_rapida
    out["sma_lenta"] = sma_lenta
    out["atr"] = atr
    out["retroceso"] = retroceso
    out["nivel_recuperacion"] = nivel_recuperacion
    out["tendencia_alcista"] = tendencia_alcista.astype(float)
    out["barrido_superficial"] = barrido_superficial.astype(float)
    out["recupero_nivel"] = recupero_nivel.astype(float)

    return out


def generate_signals(df, ma_rapida, ma_lenta, flush_barras, flush_atr, hold_barras):
    ind = indicators(df, ma_rapida, ma_lenta, flush_barras, flush_atr, hold_barras)
    close = df["close"]

    condicion_entrada = (
        (ind["tendencia_alcista"] > 0)
        & (ind["barrido_superficial"] > 0)
        & (ind["recupero_nivel"] > 0)
    ).fillna(False)

    tendencia_perdida = (close < ind["sma_rapida"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cond_arr = condicion_entrada.to_numpy()
    perdida_arr = tendencia_perdida.to_numpy()

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if not en_posicion:
            if cond_arr[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if perdida_arr[i] or barras_en_posicion >= hold_barras:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits