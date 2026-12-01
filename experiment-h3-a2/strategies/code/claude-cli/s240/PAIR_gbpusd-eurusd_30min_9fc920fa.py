import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_beta": (30, 150, "int"),
    "n_z": (15, 80, "int"),
    "z_entrada": (1.2, 3.0, "float"),
    "asim": (1.05, 2.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _rolling_beta(log_a, log_b, n_beta):
    cov = log_a.rolling(n_beta).cov(log_b)
    var = log_b.rolling(n_beta).var()
    beta = cov / var
    return beta


def indicators(df_a, df_b, n_beta, n_z, z_entrada, asim, hold_max):
    # df_a = gbpusd, df_b = eurusd
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    beta = _rolling_beta(log_a, log_b, n_beta)

    spread = log_a - beta * log_b
    media_s = spread.rolling(n_z).mean()
    std_s = spread.rolling(n_z).std()
    z_s = (spread - media_s) / std_s

    vol_a = df_a["volume"]
    vol_b = df_b["volume"]
    media_vol_a = vol_a.rolling(n_z).mean()
    media_vol_b = vol_b.rolling(n_z).mean()

    ratio_a = vol_a / media_vol_a
    ratio_b = vol_b / media_vol_b
    asimetria = ratio_a / ratio_b

    out = pd.DataFrame(index=df_a.index)
    out["beta"] = beta
    out["spread"] = spread
    out["media_s"] = media_s
    out["std_s"] = std_s
    out["z_s"] = z_s
    out["ratio_vol_gbp"] = ratio_a
    out["ratio_vol_eur"] = ratio_b
    out["asimetria"] = asimetria
    return out


def generate_signals(df_a, df_b, n_beta, n_z, z_entrada, asim, hold_max):
    ind = indicators(df_a, df_b, n_beta, n_z, z_entrada, asim, hold_max)
    z_s = ind["z_s"]
    asimetria = ind["asimetria"]

    z_salida = z_entrada * 0.4

    valid = z_s.notna() & asimetria.notna()

    spread_barato = valid & (z_s < -z_entrada) & (asimetria > asim)
    spread_caro = valid & (z_s > z_entrada) & (asimetria > asim)

    entradas_largo = spread_barato & (~spread_caro)
    entradas_corto = spread_caro & (~spread_barato)

    n = len(df_a)
    idx = df_a.index

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    z_arr = z_s.to_numpy()

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)
    entradas_largo_final = np.zeros(n, dtype=bool)
    entradas_corto_final = np.zeros(n, dtype=bool)

    for i in range(n):
        z_i = z_arr[i]
        z_valido = not math.isnan(z_i) if z_i is not None else False

        if en_largo:
            barras_en_pos += 1
            if z_valido and (abs(z_i) < z_salida):
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
            elif barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if z_valido and (abs(z_i) < z_salida):
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0
            elif barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0

        if (not en_largo) and (not en_corto):
            if entradas_largo_arr[i]:
                entradas_largo_final[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                entradas_corto_final[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo_out = pd.Series(entradas_largo_final, index=idx)
    entradas_corto_out = pd.Series(entradas_corto_final, index=idx)
    salidas_largo_out = pd.Series(salidas_largo_arr, index=idx)
    salidas_corto_out = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo_out, salidas_largo_out, entradas_corto_out, salidas_corto_out