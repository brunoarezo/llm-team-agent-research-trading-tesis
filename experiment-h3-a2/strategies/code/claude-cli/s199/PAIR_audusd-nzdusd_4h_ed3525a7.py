import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_beta": (40, 300, "int"),
    "ventana_z": (20, 150, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana_beta, ventana_z, z_entrada, z_salida, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    cov_ab = ret_a.rolling(ventana_beta).cov(ret_b)
    var_b = ret_b.rolling(ventana_beta).var()
    beta = cov_ab / var_b

    spread = log_a - beta * log_b

    media_spread = spread.rolling(ventana_z).mean()
    std_spread = spread.rolling(ventana_z).std()
    z = (spread - media_spread) / std_spread

    std_mediana = std_spread.rolling(ventana_z).median()
    filtro_dispersion = std_spread > std_mediana

    out = pd.DataFrame(index=df_a.index)
    out["beta"] = beta
    out["spread"] = spread
    out["media_spread"] = media_spread
    out["std_spread"] = std_spread
    out["std_mediana"] = std_mediana
    out["z"] = z
    out["filtro_dispersion"] = filtro_dispersion
    return out


def generate_signals(df_a, df_b, ventana_beta, ventana_z, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_beta, ventana_z, z_entrada, z_salida, hold_max)
    z = ind["z"]
    filtro = ind["filtro_dispersion"].fillna(False)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    filtro_vals = filtro.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    entradas_largo_np = np.zeros(n, dtype=bool)
    salidas_largo_np = np.zeros(n, dtype=bool)
    entradas_corto_np = np.zeros(n, dtype=bool)
    salidas_corto_np = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]

        if np.isnan(zi):
            if en_largo:
                barras_en_pos += 1
            elif en_corto:
                barras_en_pos += 1
            continue

        if en_largo:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_largo_np[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_corto_np[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if fi and zi < -z_entrada:
                entradas_largo_np[i] = True
                en_largo = True
                barras_en_pos = 0
            elif fi and zi > z_entrada:
                entradas_corto_np[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_np, index=idx)
    salidas_largo = pd.Series(salidas_largo_np, index=idx)
    entradas_corto = pd.Series(entradas_corto_np, index=idx)
    salidas_corto = pd.Series(salidas_corto_np, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto