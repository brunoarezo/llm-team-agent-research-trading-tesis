import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 80, "int"),
    "k": (0.8, 4.0, "float"),
    "hold_ref": (2, 40, "int"),
    "hold_max": (5, 120, "int"),
}


def indicators(df_a, df_b, vol_n, k, hold_ref, hold_max):
    # Convención de patas: A = xtiusd (WTI), B = xbrusd (Brent)
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()

    vol_a = ret_a.rolling(vol_n).std()

    log_spread = np.log(close_a) - np.log(close_b)
    spread_ref = log_spread.shift(hold_ref)

    df = pd.DataFrame(index=df_a.index)
    df["ret_a"] = ret_a
    df["ret_b"] = ret_b
    df["vol_a"] = vol_a
    df["log_spread"] = log_spread
    df["spread_ref"] = spread_ref
    df["umbral_pos"] = k * vol_a
    df["umbral_medio"] = (k / 2.0) * vol_a

    return df


def generate_signals(df_a, df_b, vol_n, k, hold_ref, hold_max):
    ind = indicators(df_a, df_b, vol_n, k, hold_ref, hold_max)

    ret_a = ind["ret_a"]
    ret_b = ind["ret_b"]
    vol_a = ind["vol_a"]
    log_spread = ind["log_spread"]
    spread_ref = ind["spread_ref"]

    valid = vol_a.notna() & ret_a.notna() & ret_b.notna()

    # "Spread barato" (largo el spread: comprar A=WTI, vender B=Brent)
    # cuando solo A (WTI) se dislocó a la baja con violencia y B no se movió tanto
    entradas_largo = valid & (ret_a <= -k * vol_a) & (ret_b > -(k / 2.0) * vol_a)

    # "Spread caro" (corto el spread: vender A=WTI, comprar B=Brent)
    # cuando solo A (WTI) se dislocó al alza con violencia y B no se movió tanto
    entradas_corto = valid & (ret_a >= k * vol_a) & (ret_b < (k / 2.0) * vol_a)

    # Exclusividad mutua por construcción de los umbrales (no pueden darse ambas
    # condiciones simultáneamente porque una exige ret_a <= -k*vol_a y la otra
    # ret_a >= k*vol_a), pero forzamos explícitamente por robustez numérica.
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    n = len(df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    spread_ref_valid = spread_ref.notna()
    log_spread_valid = log_spread.notna()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = df_a.index
    for i in range(n):
        # Procesar salidas de la posición abierta previamente (usando datos hasta la barra actual)
        if en_largo:
            barras_en_pos += 1
            recupero = log_spread_valid.iloc[i] and spread_ref_valid.iloc[i] and (
                log_spread.iloc[i] >= spread_ref.iloc[i]
            )
            if recupero or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            recupero = log_spread_valid.iloc[i] and spread_ref_valid.iloc[i] and (
                log_spread.iloc[i] <= spread_ref.iloc[i]
            )
            if recupero or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0

        # Procesar nuevas entradas solo si no hay posición abierta en este instante
        if not en_largo and not en_corto:
            if entradas_largo.iloc[i]:
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto.iloc[i]:
                en_corto = True
                barras_en_pos = 0
        else:
            # Si ya hay posición, no se puede emitir nueva entrada en la misma barra
            entradas_largo.iloc[i] = False
            entradas_corto.iloc[i] = False

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto