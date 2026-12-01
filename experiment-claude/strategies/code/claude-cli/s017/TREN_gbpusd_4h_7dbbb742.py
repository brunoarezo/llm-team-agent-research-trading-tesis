import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (100, 300, "int"),
    "n_corto": (10, 40, "int"),
    "salida_bars": (2, 10, "int"),
}


def indicators(df, n_largo, n_corto, salida_bars):
    sma_largo = df["close"].rolling(window=n_largo, min_periods=n_largo).mean()
    sma_corto = df["close"].rolling(window=n_corto, min_periods=n_corto).mean()

    filtro_tendencia = df["close"] > sma_largo
    debajo_corto = df["close"] < sma_corto

    # Racha de barras consecutivas con close por debajo de sma_corto
    racha_debajo = debajo_corto.groupby((~debajo_corto).cumsum()).cumcount()
    racha_debajo = racha_debajo.where(debajo_corto, 0)

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_corto"] = sma_corto
    out["filtro_tendencia"] = filtro_tendencia
    out["debajo_corto"] = debajo_corto
    out["racha_debajo_corto"] = racha_debajo
    return out


def generate_signals(df, n_largo, n_corto, salida_bars):
    ind = indicators(df, n_largo, n_corto, salida_bars)

    sma_largo = ind["sma_largo"]
    sma_corto = ind["sma_corto"]
    filtro_tendencia = ind["filtro_tendencia"]
    debajo_corto = ind["debajo_corto"]
    racha_debajo = ind["racha_debajo_corto"]

    close = df["close"]

    # Cruce al alza de sma_corto: hoy por encima, ayer por debajo
    cruce_alcista = (close > sma_corto) & debajo_corto.shift(1).fillna(False)

    entradas = cruce_alcista & filtro_tendencia
    entradas = entradas.fillna(False)

    salida_por_racha = racha_debajo >= salida_bars
    salida_por_tendencia = close < sma_largo

    salidas = (salida_por_racha | salida_por_tendencia).fillna(False)

    valid = sma_largo.notna() & sma_corto.notna()
    entradas = entradas & valid
    salidas = salidas & valid

    return entradas, salidas