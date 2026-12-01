import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_lb": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "min_disp": (0.0002, 0.01, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, z_lb, z_in, z_out, min_disp, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = np.log(close_a) - np.log(close_b)
    media = ratio.rolling(window=z_lb, min_periods=z_lb).mean()
    desv = ratio.rolling(window=z_lb, min_periods=z_lb).std()

    z = (ratio - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, z_lb, z_in, z_out, min_disp, hold_max):
    ind = indicators(df_a, df_b, z_lb, z_in, z_out, min_disp, hold_max)
    z = ind["z"]
    desv = ind["desv"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    disp_ok = desv > min_disp

    cond_barato = (z < -z_in) & disp_ok
    cond_caro = (z > z_in) & disp_ok
    cond_vuelta = z.abs() < z_out

    z_vals = z.to_numpy()
    barato_vals = cond_barato.to_numpy()
    caro_vals = cond_caro.to_numpy()
    vuelta_vals = cond_vuelta.to_numpy()
    valid_vals = z.notna().to_numpy()

    largo_arr = np.zeros(n, dtype=bool)
    salida_largo_arr = np.zeros(n, dtype=bool)
    corto_arr = np.zeros(n, dtype=bool)
    salida_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            continue

        if posicion == 0:
            if barato_vals[i]:
                largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_vals[i]:
                corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if vuelta_vals[i] or barras_en_pos >= hold_max:
                salida_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if vuelta_vals[i] or barras_en_pos >= hold_max:
                salida_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(largo_arr, index=idx)
    salidas_largo = pd.Series(salida_largo_arr, index=idx)
    entradas_corto = pd.Series(corto_arr, index=idx)
    salidas_corto = pd.Series(salida_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto