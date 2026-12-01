import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_n": (3, 30, "int"),
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 120, "int"),
}


def indicators(df_a, df_b, ret_n, z_n, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_a = close_a / close_a.shift(ret_n) - 1
    r_b = close_b / close_b.shift(ret_n) - 1

    d = r_a - r_b
    media = d.rolling(z_n).mean()
    desv = d.rolling(z_n).std()
    z = (d - media) / desv.replace(0, np.nan)

    coherencia = (np.sign(r_a) == np.sign(r_b)) & (r_a != 0) & (r_b != 0)

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["media_d"] = media
    out["desv_d"] = desv
    out["z"] = z
    out["coherencia"] = coherencia
    return out


def generate_signals(df_a, df_b, ret_n, z_n, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ret_n, z_n, z_entrada, z_salida, hold_max)
    z = ind["z"]
    coherencia = ind["coherencia"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    coh_vals = coherencia.to_numpy()

    entrada_largo_cond = (z_vals < -z_entrada) & coh_vals
    entrada_corto_cond = (z_vals > z_entrada) & coh_vals
    salida_cond = np.abs(z_vals) < z_salida

    valid = ~np.isnan(z_vals)

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        if posicion == 1:
            barras_en_pos += 1
            if salida_cond[i] or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if salida_cond[i] or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if entrada_largo_cond[i] and not entrada_corto_cond[i]:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entrada_corto_cond[i] and not entrada_largo_cond[i]:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto