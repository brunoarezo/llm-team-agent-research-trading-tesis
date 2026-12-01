import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "P": (20, 120, "int"),
    "Q": (20, 120, "int"),
    "pct_bajo": (5.0, 40.0, "float"),
    "lookback_pct": (60, 250, "int"),
    "max_barras": (15, 80, "int"),
}


def indicators(df_a, df_b, P, Q, pct_bajo, lookback_pct, max_barras):
    # df_a = usdcad (señal direccional), df_b = xtiusd (filtro de crudo)
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_crudo = close_b.pct_change(P)
    ma_usdcad = close_a.rolling(Q).mean()

    umbral_percentil = ret_crudo.rolling(lookback_pct, min_periods=lookback_pct).quantile(
        pct_bajo / 100.0
    )

    out = pd.DataFrame(index=df_a.index)
    out["close_usdcad"] = close_a
    out["close_xtiusd"] = close_b
    out["ret_crudo_P"] = ret_crudo
    out["umbral_percentil_bajo"] = umbral_percentil
    out["ma_usdcad_Q"] = ma_usdcad
    out["crudo_bajista"] = (ret_crudo < 0) & (ret_crudo < umbral_percentil)
    out["usdcad_sobre_media"] = close_a > ma_usdcad
    return out


def generate_signals(df_a, df_b, P, Q, pct_bajo, lookback_pct, max_barras):
    ind = indicators(df_a, df_b, P, Q, pct_bajo, lookback_pct, max_barras)

    condicion_entrada = ind["crudo_bajista"] & ind["usdcad_sobre_media"]
    condicion_salida_crudo = ind["ret_crudo_P"] > 0
    condicion_salida_media = ind["close_usdcad"] < ind["ma_usdcad_Q"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_posicion = False
    barras_en_posicion = 0

    cond_entrada_valida = condicion_entrada.fillna(False).to_numpy()
    cond_salida_crudo_valida = condicion_salida_crudo.fillna(False).to_numpy()
    cond_salida_media_valida = condicion_salida_media.fillna(False).to_numpy()

    entradas_arr = np.zeros(n, dtype=bool)
    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if cond_entrada_valida[i]:
                entradas_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if (
                cond_salida_crudo_valida[i]
                or cond_salida_media_valida[i]
                or barras_en_posicion >= max_barras
            ):
                salidas_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_arr, index=df_a.index)
    salidas_largo = pd.Series(salidas_arr, index=df_a.index)
    # Estrategia solo-largo del spread: no se opera el lado corto.
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto