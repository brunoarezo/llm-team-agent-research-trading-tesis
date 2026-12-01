import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_norm": (10, 80, "int"),
    "umbral": (0.5, 3.0, "float"),
    "hold_bars": (4, 48, "int"),
}


def _normalized_cum_return(df, n_norm):
    log_ret = np.log(df["close"]).diff()
    cum_log_ret = log_ret.rolling(window=n_norm, min_periods=n_norm).sum()
    vol = log_ret.rolling(window=n_norm, min_periods=n_norm).std()
    return cum_log_ret / vol.replace(0.0, np.nan)


def indicators(df_a, df_b, n_norm, umbral, hold_bars):
    norm_a = _normalized_cum_return(df_a, n_norm)
    norm_b = _normalized_cum_return(df_b, n_norm)

    spread = norm_a - norm_b

    df = pd.DataFrame(index=df_a.index)
    df["norm_ret_a"] = norm_a
    df["norm_ret_b"] = norm_b
    df["spread"] = spread
    df["umbral_sup"] = umbral
    df["umbral_inf"] = -umbral

    return df


def generate_signals(df_a, df_b, n_norm, umbral, hold_bars):
    ind = indicators(df_a, df_b, n_norm, umbral, hold_bars)
    spread = ind["spread"]

    valid = spread.notna()
    spread_prev = spread.shift(1)
    valid_prev = spread_prev.notna()

    entradas_largo = pd.Series(False, index=spread.index)
    salidas_largo = pd.Series(False, index=spread.index)
    entradas_corto = pd.Series(False, index=spread.index)
    salidas_corto = pd.Series(False, index=spread.index)

    n = len(spread)
    idx = spread.index

    en_posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_abiertas = 0

    for i in range(n):
        s = spread.iloc[i]
        s_prev = spread_prev.iloc[i]
        es_valida = bool(valid.iloc[i])
        es_valida_prev = bool(valid_prev.iloc[i])

        if en_posicion != 0:
            barras_abiertas += 1

            cruce_a_cero = False
            if es_valida and es_valida_prev:
                if en_posicion == 1 and s_prev < 0 and s >= 0:
                    cruce_a_cero = True
                elif en_posicion == -1 and s_prev > 0 and s <= 0:
                    cruce_a_cero = True

            tiempo_agotado = barras_abiertas >= hold_bars

            if cruce_a_cero or tiempo_agotado:
                if en_posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                en_posicion = 0
                barras_abiertas = 0

        if en_posicion == 0 and es_valida:
            if s < -umbral:
                entradas_largo.iloc[i] = True
                en_posicion = 1
                barras_abiertas = 0
            elif s > umbral:
                entradas_corto.iloc[i] = True
                en_posicion = -1
                barras_abiertas = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto