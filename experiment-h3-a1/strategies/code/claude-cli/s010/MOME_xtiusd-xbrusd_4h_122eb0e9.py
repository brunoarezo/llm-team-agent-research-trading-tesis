import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_mom": (10, 50, "int"),   # barras atrás para medir el momentum del spread (original: 30)
    "sma_larga": (20, 100, "int"),     # ventana de la SMA de confirmación de tendencia (original: 60)
    "sma_salida": (5, 35, "int"),      # ventana de la SMA de salida por cruce (original: 20)
}


def indicators(df_a, df_b, lookback_mom, sma_larga, sma_salida):
    # Spread logarítmico entre las dos patas (WTI vs Brent)
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])

    sma_larga_s = log_ratio.rolling(window=sma_larga).mean()
    sma_salida_s = log_ratio.rolling(window=sma_salida).mean()
    ref_lookback = log_ratio.shift(lookback_mom)

    # Distancia del spread a su SMA de salida (para detectar el cruce)
    diff_salida = log_ratio - sma_salida_s
    diff_salida_prev = diff_salida.shift(1)

    # Condiciones estructurales de "spread barato" / "spread caro"
    long_cond = (log_ratio > ref_lookback) & (log_ratio > sma_larga_s)
    short_cond = (log_ratio < ref_lookback) & (log_ratio < sma_larga_s)

    # Cruces de la SMA de salida (solo con información pasada: shift(1))
    cross_dn = (diff_salida < 0) & (diff_salida_prev >= 0)
    cross_up = (diff_salida > 0) & (diff_salida_prev <= 0)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["sma_larga"] = sma_larga_s
    out["sma_salida"] = sma_salida_s
    out["ref_lookback"] = ref_lookback
    out["diff_salida"] = diff_salida
    out["long_cond"] = long_cond
    out["short_cond"] = short_cond
    out["cross_dn"] = cross_dn
    out["cross_up"] = cross_up
    return out


def generate_signals(df_a, df_b, lookback_mom, sma_larga, sma_salida):
    ind = indicators(df_a, df_b, lookback_mom, sma_larga, sma_salida)

    long_cond = ind["long_cond"]
    short_cond = ind["short_cond"]
    cross_dn = ind["cross_dn"]
    cross_up = ind["cross_up"]

    # Entradas: mutuamente excluyentes por construcción (>, < sobre las mismas cantidades)
    entradas_largo = long_cond
    entradas_corto = short_cond

    # Salidas: se disparan por el cruce normal de la SMA de salida EN CONTRA,
    # o de inmediato si aparece la señal de entrada de la dirección opuesta
    # (giro directo del spread) -- así la salida nunca llega después de la
    # nueva entrada. Se enmascara con ~entrada_misma_direccion para que una
    # entrada y su propia salida nunca coincidan en la misma barra.
    salidas_largo = (cross_dn | short_cond) & (~long_cond)
    salidas_corto = (cross_up | long_cond) & (~short_cond)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto