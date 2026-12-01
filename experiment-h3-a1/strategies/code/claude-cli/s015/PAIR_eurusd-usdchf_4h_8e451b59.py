import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "ventana_regimen": (2, 8, "int"),
    "barras_max": (5, 60, "int"),
}


def _spread_stats(df_a, df_b, ventana, ventana_regimen):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a.add(log_b, fill_value=np.nan)
    s = s.reindex(df_a.index.union(df_b.index)).sort_index()
    s = log_a + log_b

    mu = s.rolling(window=ventana, min_periods=ventana).mean()
    sigma = s.rolling(window=ventana, min_periods=ventana).std()

    ventana_larga = ventana_regimen * ventana
    sigma_mediana = sigma.rolling(window=ventana_larga, min_periods=ventana_larga).median()

    z = (s - mu) / sigma

    return s, mu, sigma, sigma_mediana, z


def indicators(df_a, df_b, ventana, umbral_z, ventana_regimen, barras_max):
    s = np.log(df_a["close"]) + np.log(df_b["close"])
    mu = s.rolling(window=ventana, min_periods=ventana).mean()
    sigma = s.rolling(window=ventana, min_periods=ventana).std()

    ventana_larga = ventana_regimen * ventana
    sigma_mediana = sigma.rolling(window=ventana_larga, min_periods=ventana_larga).median()

    desvio = s - mu
    z = desvio / sigma
    regimen_administrado = sigma < sigma_mediana

    out = pd.DataFrame(index=s.index)
    out["s"] = s
    out["mu"] = mu
    out["sigma"] = sigma
    out["sigma_mediana"] = sigma_mediana
    out["desvio"] = desvio
    out["z"] = z
    out["regimen_administrado"] = regimen_administrado
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, ventana_regimen, barras_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, ventana_regimen, barras_max)

    s = ind["s"]
    mu = ind["mu"]
    sigma = ind["sigma"]
    desvio = ind["desvio"]
    regimen_ok = ind["regimen_administrado"]

    valido = sigma.notna() & mu.notna() & regimen_ok

    banda_entrada = umbral_z * sigma
    banda_salida = 0.25 * umbral_z * sigma
    banda_desancle = 3.0 * umbral_z * sigma

    barato = valido & (desvio < -banda_entrada)
    caro = valido & (desvio > banda_entrada)

    entradas_largo = barato & ~caro
    entradas_corto = caro & ~barato

    # Asegurar exclusividad estricta (por si acaso de empates numericos)
    ambos = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~ambos
    entradas_corto = entradas_corto & ~ambos

    cerca_centro = desvio.abs() < banda_salida
    desanclado = desvio.abs() > banda_desancle
    sigma_invalida = sigma.isna() | mu.isna()

    condicion_salida_generica = cerca_centro | desanclado | sigma_invalida

    n = len(s)
    idx = s.index

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    barras_en_pos = 0
    en_corto = False
    barras_en_pos_c = 0

    entradas_largo_arr = entradas_largo.values
    entradas_corto_arr = entradas_corto.values
    salir_generico_arr = condicion_salida_generica.values

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if salir_generico_arr[i] or barras_en_pos >= barras_max:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0

        if en_corto:
            barras_en_pos_c += 1
            if salir_generico_arr[i] or barras_en_pos_c >= barras_max:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos_c = 0

        if not en_largo and not en_corto:
            if entradas_largo_arr[i]:
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                en_corto = True
                barras_en_pos_c = 0

    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto