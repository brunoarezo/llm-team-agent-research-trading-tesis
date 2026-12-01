import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ret": (3, 40, "int"),
    "n_vol": (10, 120, "int"),
    "k_entrada": (0.5, 3.0, "float"),
    "k_salida": (0.1, 2.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _retorno_diferencial(df_a, df_b, n_ret):
    close_a = df_a["close"]
    close_b = df_b["close"]
    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    ret_a = close_a.pct_change(n_ret)
    ret_b = close_b.pct_change(n_ret)

    diff = ret_a - ret_b
    return diff, idx


def indicators(df_a, df_b, n_ret, n_vol, k_entrada, k_salida, hold_max):
    diff, idx = _retorno_diferencial(df_a, df_b, n_ret)

    vol = diff.rolling(window=n_vol, min_periods=n_vol).std()

    umbral_entrada_largo = -k_entrada * vol
    umbral_entrada_corto = k_entrada * vol
    umbral_salida_largo = -k_salida * vol
    umbral_salida_corto = k_salida * vol

    out = pd.DataFrame(index=idx)
    out["diff_retorno"] = diff
    out["vol_diff"] = vol
    out["umbral_entrada_largo"] = umbral_entrada_largo
    out["umbral_entrada_corto"] = umbral_entrada_corto
    out["umbral_salida_largo"] = umbral_salida_largo
    out["umbral_salida_corto"] = umbral_salida_corto

    return out


def generate_signals(df_a, df_b, n_ret, n_vol, k_entrada, k_salida, hold_max):
    ind = indicators(df_a, df_b, n_ret, n_vol, k_entrada, k_salida, hold_max)

    diff = ind["diff_retorno"]
    vol = ind["vol_diff"]

    valido = diff.notna() & vol.notna() & (vol > 0)

    entradas_largo = valido & (diff < (-k_entrada * vol))
    entradas_corto = valido & (diff > (k_entrada * vol))

    # Exclusividad: si por algún motivo ambas condiciones se cumplen a la vez
    # (vol muy pequeña y diff en un extremo numérico raro), se descartan ambas.
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_largo = valido & (diff > (-k_salida * vol))
    salidas_corto = valido & (diff < (k_salida * vol))

    # hold_max: cierre forzado tras n barras desde la entrada, aplicado
    # mediante conteo de barras transcurridas desde la última entrada,
    # usando solo información pasada (sin mirar al futuro).
    n = len(diff)
    idx = diff.index

    salida_largo_vals = salidas_largo.values
    salida_corto_vals = salidas_corto.values
    entrada_largo_vals = entradas_largo.values
    entrada_corto_vals = entradas_corto.values
    valido_vals = valido.values

    barras_desde_entrada_largo = np.zeros(n, dtype=np.int64)
    barras_desde_entrada_corto = np.zeros(n, dtype=np.int64)

    en_largo = False
    en_corto = False
    contador_largo = 0
    contador_corto = 0

    salida_largo_final = np.zeros(n, dtype=bool)
    salida_corto_final = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valido_vals[i]:
            # sin datos suficientes aun, no se abren ni cierran posiciones
            if en_largo:
                contador_largo += 1
            if en_corto:
                contador_corto += 1
            continue

        # Gestionar salida de largo (por reversión o por tiempo máximo)
        if en_largo:
            contador_largo += 1
            if salida_largo_vals[i] or contador_largo >= hold_max:
                salida_largo_final[i] = True
                en_largo = False
                contador_largo = 0

        # Gestionar salida de corto (por reversión o por tiempo máximo)
        if en_corto:
            contador_corto += 1
            if salida_corto_vals[i] or contador_corto >= hold_max:
                salida_corto_final[i] = True
                en_corto = False
                contador_corto = 0

        # Gestionar nuevas entradas (solo si no se está ya en esa dirección)
        if not en_largo and entrada_largo_vals[i] and not en_corto:
            en_largo = True
            contador_largo = 0
        if not en_corto and entrada_corto_vals[i] and not en_largo:
            en_corto = True
            contador_corto = 0

    entradas_largo_out = pd.Series(entrada_largo_vals, index=idx) & valido
    entradas_corto_out = pd.Series(entrada_corto_vals, index=idx) & valido
    salidas_largo_out = pd.Series(salida_largo_final, index=idx)
    salidas_corto_out = pd.Series(salida_corto_final, index=idx)

    return entradas_largo_out, salidas_largo_out, entradas_corto_out, salidas_corto_out