import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 100, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "n_shock": (2, 20, "int"),
    "min_disloc": (0.3, 2.0, "float"),
    "hold_max": (5, 60, "int"),
}

Z_SALIDA = 0.4  # umbral fijo de retorno a la media, definido por la idea


def indicators(df_a, df_b, lookback, z_entrada, n_shock, min_disloc, hold_max):
    idx = df_a.index.intersection(df_b.index)

    close_a = df_a["close"].reindex(idx).astype(float)
    close_b = df_b["close"].reindex(idx).astype(float)

    spread = np.log(close_a) - np.log(close_b)
    media_movil = spread.rolling(lookback, min_periods=lookback).mean()
    sigma = spread.rolling(lookback, min_periods=lookback).std(ddof=0)
    z = (spread - media_movil) / sigma

    # Choque reciente: cuánto se movió el spread en las últimas n_shock barras,
    # comparado contra la propia desviación típica del spread (solo pasado).
    shock = (spread - spread.shift(n_shock)).abs()
    shock_umbral = min_disloc * sigma
    disloc_choque = (shock > shock_umbral) & shock.notna() & shock_umbral.notna()

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_movil": media_movil,
            "sigma": sigma,
            "z": z,
            "shock": shock,
            "shock_umbral": shock_umbral,
            "disloc_choque": disloc_choque.astype(bool),
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, lookback, z_entrada, n_shock, min_disloc, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entrada, n_shock, min_disloc, hold_max)
    idx = ind.index
    n = len(idx)

    # Copias propias en numpy (evita el error de "read-only" al escribir
    # sobre vistas de arrays de pandas).
    z_vals = np.asarray(ind["z"].to_numpy(), dtype=float).copy()
    disloc_vals = np.asarray(ind["disloc_choque"].to_numpy(), dtype=bool).copy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0: plano, 1: largo el spread, -1: corto el spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        di = disloc_vals[i]
        z_valido = not math.isnan(zi)

        if posicion == 0:
            if z_valido and di and zi < -z_entrada:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif z_valido and di and zi > z_entrada:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = (z_valido and abs(zi) < Z_SALIDA) or (barras_en_posicion >= hold_max)
            if salir:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, dtype=bool)
    salidas_largo = pd.Series(salidas_largo, index=idx, dtype=bool)
    entradas_corto = pd.Series(entradas_corto, index=idx, dtype=bool)
    salidas_corto = pd.Series(salidas_corto, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto