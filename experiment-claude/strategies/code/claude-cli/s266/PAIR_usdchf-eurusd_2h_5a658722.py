import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ancla_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _log_norm(df, ancla_n):
    log_close = np.log(df["close"])
    media = log_close.rolling(ancla_n).mean()
    sigma = log_close.rolling(ancla_n).std()
    z = (log_close - media) / sigma
    return log_close, media, sigma, z


def indicators(df_a, df_b, ancla_n, z_entrada, z_salida, hold_max):
    log_a, media_a, sigma_a, norm_a = _log_norm(df_a, ancla_n)
    log_b, media_b, sigma_b, norm_b = _log_norm(df_b, ancla_n)

    # usdchf y eurusd cotizan el dolar en sentidos opuestos: sumar los
    # normalizados captura el residuo europeo (EURCHF implicito) anclado
    # por el SNB, cancelando el factor dolar comun.
    spread = norm_a + norm_b

    media_spread = spread.rolling(ancla_n).mean()
    sigma_spread = spread.rolling(ancla_n).std()
    z_spread = (spread - media_spread) / sigma_spread

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["sigma_a"] = sigma_a
    out["sigma_b"] = sigma_b
    out["spread"] = spread
    out["media_spread"] = media_spread
    out["sigma_spread"] = sigma_spread
    out["z_spread"] = z_spread
    return out


def generate_signals(df_a, df_b, ancla_n, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ancla_n, z_entrada, z_salida, hold_max)

    z = ind["z_spread"]
    sigma_a = ind["sigma_a"]
    sigma_b = ind["sigma_b"]

    valido = (sigma_a > 0) & (sigma_b > 0) & z.notna()

    entradas_largo = valido & (z < -z_entrada)
    entradas_corto = valido & (z > z_entrada)

    # Salida por reversion: |z| cruza por debajo de z_salida (hacia cero)
    salida_reversion = valido & (z.abs() < z_salida)

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salida_rev_arr = salida_reversion.to_numpy()
    sal_largo_arr = np.zeros(n, dtype=bool)
    sal_corto_arr = np.zeros(n, dtype=bool)
    ent_largo_final = np.zeros(n, dtype=bool)
    ent_corto_final = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if salida_rev_arr[i] or barras_en_pos >= hold_max:
                sal_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if salida_rev_arr[i] or barras_en_pos >= hold_max:
                sal_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if entradas_largo_arr[i]:
                ent_largo_final[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                ent_corto_final[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_largo_final, index=df_a.index)
    entradas_corto = pd.Series(ent_corto_final, index=df_a.index)
    salidas_largo = pd.Series(sal_largo_arr, index=df_a.index)
    salidas_corto = pd.Series(sal_corto_arr, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto