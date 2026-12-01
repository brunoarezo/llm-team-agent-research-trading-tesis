import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "q_lento": (60, 200, "int"),
    "q_mom": (10, 60, "int"),
    "max_barras": (60, 200, "int"),
}


def _ratio(df_a, df_b):
    close_a = df_a["close"]
    close_b = df_b["close"]
    r = np.log(close_a) - np.log(close_b)
    return r


def indicators(df_a, df_b, q_lento, q_mom, max_barras):
    r = _ratio(df_a, df_b)
    media_lenta = r.rolling(window=q_lento, min_periods=q_lento).mean()

    cambio_mom = r.diff(q_mom)

    dif = r - media_lenta
    dif_prev = dif.shift(1)

    cruce_arriba = (dif > 0) & (dif_prev <= 0)
    cruce_abajo = (dif < 0) & (dif_prev >= 0)

    out = pd.DataFrame(index=r.index)
    out["ratio"] = r
    out["media_lenta"] = media_lenta
    out["cambio_mom"] = cambio_mom
    out["dif"] = dif
    out["cruce_arriba"] = cruce_arriba
    out["cruce_abajo"] = cruce_abajo
    return out


def generate_signals(df_a, df_b, q_lento, q_mom, max_barras):
    ind = indicators(df_a, df_b, q_lento, q_mom, max_barras)

    valido = ind["media_lenta"].notna() & ind["cambio_mom"].notna()

    entradas_largo = (ind["cruce_arriba"] & (ind["cambio_mom"] > 0) & valido).fillna(False)
    entradas_corto = (ind["cruce_abajo"] & (ind["cambio_mom"] < 0) & valido).fillna(False)

    # Exclusividad estricta entre señales de entrada
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    n = len(ind)
    salidas_largo = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    cambio_signo = np.sign(ind["cambio_mom"].fillna(0.0))
    cambio_signo_prev = cambio_signo.shift(1)
    cambio_de_signo = (cambio_signo != cambio_signo_prev) & cambio_signo_prev.notna() & (cambio_signo != 0) & (cambio_signo_prev != 0)

    cruce_abajo_vals = ind["cruce_abajo"].to_numpy()
    cruce_arriba_vals = ind["cruce_arriba"].to_numpy()
    cambio_de_signo_vals = cambio_de_signo.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)
    entradas_largo_vals = entradas_largo.to_numpy()
    entradas_corto_vals = entradas_corto.to_numpy()

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            salir = cruce_abajo_vals[i] or cambio_de_signo_vals[i] or (barras_en_pos >= max_barras)
            if salir:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = cruce_arriba_vals[i] or cambio_de_signo_vals[i] or (barras_en_pos >= max_barras)
            if salir:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo_vals[i]:
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                en_corto = True
                barras_en_pos = 0

    salidas_largo = pd.Series(salidas_largo_arr, index=ind.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=ind.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto