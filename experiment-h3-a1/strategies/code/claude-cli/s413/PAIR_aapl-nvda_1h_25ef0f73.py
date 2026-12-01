import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vent": (20, 150, "int"),
    "umbral": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "hold_max": (3, 25, "int"),
}


def _session_bar_index(idx):
    # Numero de barra dentro de cada dia de sesion (0 = primera barra del dia)
    dias = pd.Series(idx.date, index=idx)
    return dias.groupby(dias).cumcount()


def indicators(df_a, df_b, vent, umbral, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    c = close_a / close_b

    med = c.rolling(window=vent, min_periods=vent).median()
    mad = (c - med).abs().rolling(window=vent, min_periods=vent).median()
    mad_safe = mad.replace(0.0, np.nan)

    z = (c - med) / mad_safe

    bar_idx = _session_bar_index(c.index)

    out = pd.DataFrame(index=c.index)
    out["cociente"] = c
    out["mediana"] = med
    out["mad"] = mad
    out["z"] = z
    out["bar_idx"] = bar_idx
    return out


def generate_signals(df_a, df_b, vent, umbral, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, vent, umbral, umbral_salida, hold_max)
    z = ind["z"]
    bar_idx = ind["bar_idx"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_prev = z.shift(1)
    sesion_ok = bar_idx >= 2  # exige al menos dos barras previas en la sesion

    # Entrada largo spread: cociente barato (c muy por debajo de su mediana)
    # z < -umbral y la barra anterior no estaba ya por debajo de -umbral (solo el cruce)
    cond_entrada_largo = (
        (z < -umbral)
        & (z_prev >= -umbral)
        & sesion_ok
        & z.notna()
        & z_prev.notna()
    )

    # Entrada corto spread: cociente caro (c muy por encima de su mediana)
    cond_entrada_corto = (
        (z > umbral)
        & (z_prev <= umbral)
        & sesion_ok
        & z.notna()
        & z_prev.notna()
    )

    # Nunca ambas a la vez (no deberia poder pasar, pero por seguridad se excluyen)
    choque = cond_entrada_largo & cond_entrada_corto
    cond_entrada_largo = cond_entrada_largo & ~choque
    cond_entrada_corto = cond_entrada_corto & ~choque

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values
    entrada_largo_vals = cond_entrada_largo.values
    entrada_corto_vals = cond_entrada_corto.values

    sal_largo = np.zeros(n, dtype=bool)
    sal_corto = np.zeros(n, dtype=bool)
    ent_largo = np.zeros(n, dtype=bool)
    ent_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        zi_valido = not (zi != zi)  # not NaN

        if en_largo:
            barras_en_pos += 1
            salir = False
            if zi_valido:
                if zi >= -umbral_salida:
                    salir = True
                elif zi < -3.5:
                    salir = True
            if barras_en_pos >= hold_max:
                salir = True
            if salir:
                sal_largo[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = False
            if zi_valido:
                if zi <= umbral_salida:
                    salir = True
                elif zi > 3.5:
                    salir = True
            if barras_en_pos >= hold_max:
                salir = True
            if salir:
                sal_corto[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entrada_largo_vals[i]:
                ent_largo[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entrada_corto_vals[i]:
                ent_corto[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_largo, index=idx)
    salidas_largo = pd.Series(sal_largo, index=idx)
    entradas_corto = pd.Series(ent_corto, index=idx)
    salidas_corto = pd.Series(sal_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto