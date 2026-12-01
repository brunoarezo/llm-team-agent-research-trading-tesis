import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (2, 12, "int"),
    "vol_n": (20, 100, "int"),
    "umbral_sigma": (1.0, 3.5, "float"),
    "rev_frac": (0.2, 0.9, "float"),
    "hold_max": (5, 60, "int"),
}


def _k_bar_return(close, k):
    return close / close.shift(k) - 1.0


def indicators(df_a, df_b, k, vol_n, umbral_sigma, rev_frac, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a_1 = close_a.pct_change()
    ret_b_1 = close_b.pct_change()

    ret_a_k = _k_bar_return(close_a, k)
    ret_b_k = _k_bar_return(close_b, k)

    sigma_a = ret_a_1.rolling(vol_n).std() * math.sqrt(k)
    sigma_b = ret_b_1.rolling(vol_n).std() * math.sqrt(k)

    z_a = ret_a_k / sigma_a.replace(0.0, np.nan)
    z_b = ret_b_k / sigma_b.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a_k"] = ret_a_k
    out["ret_b_k"] = ret_b_k
    out["sigma_a"] = sigma_a
    out["sigma_b"] = sigma_b
    out["z_a"] = z_a
    out["z_b"] = z_b
    return out


def generate_signals(df_a, df_b, k, vol_n, umbral_sigma, rev_frac, hold_max):
    ind = indicators(df_a, df_b, k, vol_n, umbral_sigma, rev_frac, hold_max)
    z_a = ind["z_a"]
    z_b = ind["z_b"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    contenido = 0.5

    # Dislocacion de una sola pata: B (nzdusd, df_b) se desplaza con fuerza,
    # A (audusd, df_a) permanece contenido -> spread barato -> largo el spread.
    b_baja_fuerte = z_b < -umbral_sigma
    b_sube_fuerte = z_b > umbral_sigma
    a_contenido = z_a.abs() <= contenido
    b_contenido = z_b.abs() <= contenido
    a_baja_fuerte = z_a < -umbral_sigma
    a_sube_fuerte = z_a > umbral_sigma

    cond_largo = b_baja_fuerte & a_contenido
    cond_corto = b_sube_fuerte & a_contenido

    # Dislocacion simetrica adicional: A se desplaza solo, B contenido,
    # produce la misma direccion de spread (misma logica de una-pata).
    cond_largo_alt = a_sube_fuerte & b_contenido
    cond_corto_alt = a_baja_fuerte & b_contenido

    cond_largo_final = cond_largo | cond_largo_alt
    cond_corto_final = (cond_corto | cond_corto_alt) & ~cond_largo_final

    cond_largo_final = cond_largo_final.fillna(False).to_numpy()
    cond_corto_final = cond_corto_final.fillna(False).to_numpy()

    ret_a_k_arr = ind["ret_a_k"].to_numpy()
    ret_b_k_arr = ind["ret_b_k"].to_numpy()
    close_a = df_a["close"].to_numpy()
    close_b = df_b["close"].to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    direccion = 0  # 1 = largo spread, -1 = corto spread
    entry_i = -1
    disloc_inicial = 0.0
    px_a_entry = 0.0
    px_b_entry = 0.0

    for i in range(n):
        if not en_posicion:
            if cond_largo_final[i]:
                entradas_largo_arr[i] = True
                en_posicion = True
                direccion = 1
                entry_i = i
                d = ret_a_k_arr[i] - ret_b_k_arr[i]
                disloc_inicial = d if not np.isnan(d) else 0.0
                px_a_entry = close_a[i]
                px_b_entry = close_b[i]
            elif cond_corto_final[i]:
                entradas_corto_arr[i] = True
                en_posicion = True
                direccion = -1
                entry_i = i
                d = ret_a_k_arr[i] - ret_b_k_arr[i]
                disloc_inicial = d if not np.isnan(d) else 0.0
                px_a_entry = close_a[i]
                px_b_entry = close_b[i]
        else:
            bars_held = i - entry_i
            ret_rel_desde_entrada = (close_a[i] / px_a_entry - 1.0) - (close_b[i] / px_b_entry - 1.0)

            salir = False
            if bars_held >= hold_max:
                salir = True
            elif disloc_inicial != 0.0:
                revertido = ret_rel_desde_entrada / disloc_inicial
                if direccion == 1:
                    if revertido <= -rev_frac:
                        salir = True
                else:
                    if revertido <= -rev_frac:
                        salir = True

            if salir:
                if direccion == 1:
                    salidas_largo_arr[i] = True
                else:
                    salidas_corto_arr[i] = True
                en_posicion = False
                direccion = 0
                entry_i = -1
                disloc_inicial = 0.0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto