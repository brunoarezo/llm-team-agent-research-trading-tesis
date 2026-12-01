import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "k_entrada": (1.0, 3.5, "float"),
    "ratio_pata": (0.2, 0.8, "float"),
    "f_salida": (0.3, 0.9, "float"),
    "hold_max": (4, 60, "int"),
}


def indicators(df_a, df_b, ventana, k_entrada, ratio_pata, f_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_a = np.log(close_a / close_a.shift(1))
    r_b = np.log(close_b / close_b.shift(1))

    d = r_a - r_b
    sd = d.rolling(ventana, min_periods=ventana).std()

    abs_a = r_a.abs()
    abs_b = r_b.abs()
    max_abs = pd.concat([abs_a, abs_b], axis=1).max(axis=1)
    min_abs = pd.concat([abs_a, abs_b], axis=1).min(axis=1)

    # movimiento de una sola pata: la pata rezagada se mueve menos de
    # ratio_pata veces lo que se mueve la pata desplazada
    single_leg = min_abs < (ratio_pata * max_abs)

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["sd_d"] = sd
    out["single_leg"] = single_leg
    out["umbral_pos"] = k_entrada * sd
    out["umbral_neg"] = -k_entrada * sd
    return out


def generate_signals(df_a, df_b, ventana, k_entrada, ratio_pata, f_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, k_entrada, ratio_pata, f_salida, hold_max)

    d = ind["d"]
    sd = ind["sd_d"]
    single_leg = ind["single_leg"]

    n = len(df_a.index)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = sd.notna() & d.notna() & single_leg.notna()

    cond_largo = valid & single_leg & (d < (-k_entrada * sd))
    cond_corto = valid & single_leg & (d > (k_entrada * sd))

    # exclusividad garantizada por diseño (condiciones mutuamente excluyentes
    # porque dependen de signos opuestos de d), pero se refuerza explícitamente
    cond_corto = cond_corto & (~cond_largo)

    d_vals = d.values
    cond_largo_vals = cond_largo.values
    cond_corto_vals = cond_corto.values

    entradas_largo_vals = np.zeros(n, dtype=bool)
    salidas_largo_vals = np.zeros(n, dtype=bool)
    entradas_corto_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0
    d_inicial = 0.0
    d_acum = 0.0

    for i in range(n):
        di = d_vals[i]
        if np.isnan(di):
            di_safe = 0.0
        else:
            di_safe = di

        if posicion == 0:
            if cond_largo_vals[i]:
                posicion = 1
                barras_en_pos = 0
                d_inicial = di_safe
                d_acum = di_safe
                entradas_largo_vals[i] = True
            elif cond_corto_vals[i]:
                posicion = -1
                barras_en_pos = 0
                d_inicial = di_safe
                d_acum = di_safe
                entradas_corto_vals[i] = True
        else:
            barras_en_pos += 1
            d_acum += di_safe

            salir = False
            if barras_en_pos >= hold_max:
                salir = True
            else:
                if posicion == 1:
                    # d_inicial es negativo (spread barato). La reversion
                    # significa que d_acum ha subido de vuelta hacia 0
                    # al menos una fraccion f_salida del movimiento inicial.
                    reversion = d_acum - d_inicial
                    objetivo = -d_inicial * f_salida
                    if d_inicial < 0 and reversion >= objetivo:
                        salir = True
                else:
                    reversion = d_inicial - d_acum
                    objetivo = d_inicial * f_salida
                    if d_inicial > 0 and reversion >= objetivo:
                        salir = True

            if salir:
                if posicion == 1:
                    salidas_largo_vals[i] = True
                else:
                    salidas_corto_vals[i] = True
                posicion = 0
                barras_en_pos = 0
                d_inicial = 0.0
                d_acum = 0.0

    entradas_largo = pd.Series(entradas_largo_vals, index=idx)
    salidas_largo = pd.Series(salidas_largo_vals, index=idx)
    entradas_corto = pd.Series(entradas_corto_vals, index=idx)
    salidas_corto = pd.Series(salidas_corto_vals, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto