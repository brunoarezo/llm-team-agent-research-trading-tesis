import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_rapida": (5, 50, "int"),
    "ma_lenta": (55, 220, "int"),
    "mom_lookback": (15, 120, "int"),
    "salida_lookback": (5, 40, "int"),
}


def indicators(df_a, df_b, ma_rapida, ma_lenta, mom_lookback, salida_lookback):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    sma_rapida = spread.rolling(ma_rapida).mean()
    sma_lenta = spread.rolling(ma_lenta).mean()

    momentum = spread - spread.shift(mom_lookback)

    salida_min = spread.rolling(salida_lookback).min()

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["sma_rapida"] = sma_rapida
    out["sma_lenta"] = sma_lenta
    out["momentum"] = momentum
    out["salida_min"] = salida_min

    return out


def generate_signals(df_a, df_b, ma_rapida, ma_lenta, mom_lookback, salida_lookback):
    ind = indicators(df_a, df_b, ma_rapida, ma_lenta, mom_lookback, salida_lookback)

    spread = ind["spread"]
    sma_rapida = ind["sma_rapida"]
    sma_lenta = ind["sma_lenta"]
    momentum = ind["momentum"]
    salida_min = ind["salida_min"]

    cruce_alcista = sma_rapida > sma_lenta
    cruce_bajista = sma_rapida < sma_lenta
    momentum_positivo = momentum > 0
    momentum_negativo = momentum < 0

    # Rompe el mínimo (o máximo, por simetría) de salida_lookback velas previas,
    # usando el spread ya desplazado para no mirar la barra en curso.
    rompe_min_salida = spread < salida_min

    salida_max = spread.rolling(salida_lookback).max()
    rompe_max_salida = spread > salida_max

    entradas_largo_raw = cruce_alcista & momentum_positivo
    salidas_largo_raw = cruce_bajista | rompe_min_salida

    entradas_corto_raw = cruce_bajista & momentum_negativo
    salidas_corto_raw = cruce_alcista | rompe_max_salida

    # Todo con shift(1): la señal se calcula sobre la barra ya formada anterior.
    entradas_largo = entradas_largo_raw.shift(1).fillna(False)
    salidas_largo = salidas_largo_raw.shift(1).fillna(False)
    entradas_corto = entradas_corto_raw.shift(1).fillna(False)
    salidas_corto = salidas_corto_raw.shift(1).fillna(False)

    # Exclusividad: una entrada en corto anula la entrada en largo en la misma barra, y viceversa
    # (no debería ocurrir por construcción ya que cruce_alcista y cruce_bajista son mutuamente
    # excluyentes, pero se fuerza explícitamente por seguridad).
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    entradas_largo = entradas_largo.astype(bool)
    salidas_largo = salidas_largo.astype(bool)
    entradas_corto = entradas_corto.astype(bool)
    salidas_corto = salidas_corto.astype(bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto