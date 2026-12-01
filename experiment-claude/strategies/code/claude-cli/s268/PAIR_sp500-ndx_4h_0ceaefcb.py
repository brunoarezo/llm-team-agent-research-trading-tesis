import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (150, 400, "int"),
    "n_corto": (10, 60, "int"),
    "n_choque": (2, 15, "int"),
    "k_entrada": (1.0, 4.0, "float"),
    "k_choque": (1.0, 4.0, "float"),
}


def indicators(df_a, df_b, n_largo, n_corto, n_choque, k_entrada, k_choque):
    n_largo = int(n_largo)
    n_corto = int(n_corto)
    n_choque = int(n_choque)

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ratio = log_a - log_b
    m = ratio.rolling(n_largo, min_periods=n_largo).mean()

    diff_ratio = ratio.diff()
    sigma_corto = diff_ratio.rolling(n_corto, min_periods=n_corto).std()

    d = (ratio - m) / sigma_corto.replace(0, np.nan)

    choque = ratio.diff(n_choque)
    sigma_choque = diff_ratio.rolling(n_choque, min_periods=n_choque).std() * np.sqrt(n_choque)
    choque_z = choque / sigma_choque.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media_larga"] = m
    out["sigma_corto"] = sigma_corto
    out["d"] = d
    out["choque"] = choque
    out["sigma_choque"] = sigma_choque
    out["choque_z"] = choque_z
    return out


def generate_signals(df_a, df_b, n_largo, n_corto, n_choque, k_entrada, k_choque):
    ind = indicators(df_a, df_b, n_largo, n_corto, n_choque, k_entrada, k_choque)
    d = ind["d"]
    choque_z = ind["choque_z"]

    d = d.fillna(0.0)
    choque_z = choque_z.fillna(0.0)

    k_salida = 0.0

    barato = (d < -k_entrada) & (choque_z < -k_choque)
    caro = (d > k_entrada) & (choque_z > k_choque)

    entradas_largo = barato & ~caro
    entradas_corto = caro & ~barato

    salidas_largo = d >= -k_salida
    salidas_corto = d <= k_salida

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    solapadas = entradas_largo & entradas_corto
    if solapadas.any():
        entradas_largo = entradas_largo & ~solapadas
        entradas_corto = entradas_corto & ~solapadas

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto