import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rapida": (5, 40, "int"),
    "n_lenta": (30, 150, "int"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, n_rapida, n_lenta, hold_max):
    common_index = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_index, "close"]
    close_b = df_b.loc[common_index, "close"]

    spread = np.log(close_a) - np.log(close_b)
    sma_rapida = spread.rolling(window=n_rapida, min_periods=n_rapida).mean()
    sma_lenta = spread.rolling(window=n_lenta, min_periods=n_lenta).mean()

    tendencia_alcista = sma_rapida > sma_lenta
    tendencia_bajista = sma_rapida < sma_lenta

    retroceso_bajo_rapida = spread < sma_rapida
    retroceso_sobre_rapida = spread > sma_rapida

    out = pd.DataFrame(index=common_index)
    out["spread"] = spread
    out["sma_rapida"] = sma_rapida
    out["sma_lenta"] = sma_lenta
    out["tendencia_alcista"] = tendencia_alcista
    out["tendencia_bajista"] = tendencia_bajista
    out["retroceso_bajo_rapida"] = retroceso_bajo_rapida
    out["retroceso_sobre_rapida"] = retroceso_sobre_rapida

    return out


def generate_signals(df_a, df_b, n_rapida, n_lenta, hold_max):
    ind = indicators(df_a, df_b, n_rapida, n_lenta, hold_max)

    spread = ind["spread"]
    sma_rapida = ind["sma_rapida"]
    tendencia_alcista = ind["tendencia_alcista"]
    tendencia_bajista = ind["tendencia_bajista"]

    valid = spread.notna() & sma_rapida.notna() & tendencia_alcista.notna()

    spread_prev = spread.shift(1)
    sma_rapida_prev = sma_rapida.shift(1)
    tendencia_alcista_prev = tendencia_alcista.shift(1)
    tendencia_bajista_prev = tendencia_bajista.shift(1)

    retroceso_bajo_rapida_actual = spread < sma_rapida
    retroceso_sobre_rapida_actual = spread > sma_rapida

    retroceso_bajo_rapida_previo = spread_prev < sma_rapida_prev
    retroceso_sobre_rapida_previo = spread_prev > sma_rapida_prev

    entradas_largo = (
        tendencia_alcista
        & retroceso_bajo_rapida_previo.fillna(False)
        & retroceso_sobre_rapida_actual
        & valid
    )

    entradas_corto = (
        tendencia_bajista
        & retroceso_sobre_rapida_previo.fillna(False)
        & retroceso_bajo_rapida_actual
        & valid
    )

    cruce_a_favor_largo = retroceso_bajo_rapida_previo.fillna(False) & retroceso_sobre_rapida_actual
    cruce_a_favor_corto = retroceso_sobre_rapida_previo.fillna(False) & retroceso_bajo_rapida_actual

    ruptura_tendencia_alcista = tendencia_alcista_prev.fillna(False) & tendencia_bajista
    ruptura_tendencia_bajista = tendencia_bajista_prev.fillna(False) & tendencia_alcista

    salidas_largo_base = (cruce_a_favor_largo | ruptura_tendencia_alcista) & valid
    salidas_corto_base = (cruce_a_favor_corto | ruptura_tendencia_bajista) & valid

    entradas_largo = entradas_largo & ~entradas_corto
    entradas_corto = entradas_corto & ~entradas_largo

    n = len(spread)
    idx = spread.index

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_largo_base_arr = salidas_largo_base.to_numpy()
    salidas_corto_base_arr = salidas_corto_base.to_numpy()

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if salidas_largo_base_arr[i] or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if salidas_corto_base_arr[i] or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_arr[i]:
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                en_corto = True
                barras_en_pos = 0

    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto