import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_larga": (150, 550, "int"),
    "ma_corta": (20, 150, "int"),
    "lookback": (30, 150, "int"),
    "hold_max": (80, 320, "int"),
}


def indicators(df_a, df_b, ma_larga, ma_corta, lookback, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    s = (log_a - log_b).dropna()
    s = s.reindex(df_a.index)

    ma_larga_s = s.rolling(window=ma_larga, min_periods=ma_larga).mean()
    ma_corta_s = s.rolling(window=ma_corta, min_periods=ma_corta).mean()
    s_lag = s.shift(lookback)

    por_encima_larga = s > ma_larga_s
    por_encima_lookback = s > s_lag
    corta_sobre_larga = ma_corta_s > ma_larga_s

    por_debajo_corta = s < ma_corta_s
    corta_bajo_larga = ma_corta_s < ma_larga_s

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["ma_larga_s"] = ma_larga_s
    out["ma_corta_s"] = ma_corta_s
    out["s_lag"] = s_lag
    out["por_encima_larga"] = por_encima_larga
    out["por_encima_lookback"] = por_encima_lookback
    out["corta_sobre_larga"] = corta_sobre_larga
    out["por_debajo_corta"] = por_debajo_corta
    out["corta_bajo_larga"] = corta_bajo_larga

    return out


def generate_signals(df_a, df_b, ma_larga, ma_corta, lookback, hold_max):
    ind = indicators(df_a, df_b, ma_larga, ma_corta, lookback, hold_max)

    valid = (
        ind["s"].notna()
        & ind["ma_larga_s"].notna()
        & ind["ma_corta_s"].notna()
        & ind["s_lag"].notna()
    )

    # Condicion de entrada en largo del spread: tendencia alcista persistente
    cond_entrada_largo = (
        ind["por_encima_larga"] & ind["por_encima_lookback"] & ind["corta_sobre_larga"]
    ) & valid

    # Condicion de entrada en corto del spread: tendencia bajista persistente (simetrica)
    cond_entrada_corto = (
        (~ind["por_encima_larga"]) & (~ind["por_encima_lookback"]) & (~ind["corta_sobre_larga"])
    ) & valid

    # Condicion de salida por estructura invertida de medias
    cond_salida_estructura_largo = (ind["por_debajo_corta"] | ind["corta_bajo_larga"]) & valid
    cond_salida_estructura_corto = ((~ind["por_debajo_corta"]) | (~ind["corta_bajo_larga"])) & valid

    n = len(df_a.index)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0: fuera, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    idx = df_a.index
    for i in range(n):
        if not valid.iloc[i]:
            continue

        if posicion == 0:
            if cond_entrada_largo.iloc[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_entrada_corto.iloc[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salida_por_tiempo = barras_en_pos >= hold_max
            if cond_salida_estructura_largo.iloc[i] or salida_por_tiempo:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salida_por_tiempo = barras_en_pos >= hold_max
            if cond_salida_estructura_corto.iloc[i] or salida_por_tiempo:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto