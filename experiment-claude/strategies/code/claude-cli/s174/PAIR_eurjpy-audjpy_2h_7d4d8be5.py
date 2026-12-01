import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.2, 1.5, "float"),
    "disp_min": (0.0005, 0.02, "float"),
    "hold_max": (5, 80, "int"),
}


def _log_ratio(df_a, df_b):
    ratio = df_a["close"] / df_b["close"]
    return np.log(ratio)


def indicators(df_a, df_b, z_n, z_entrada, z_salida, disp_min, hold_max):
    log_ratio = _log_ratio(df_a, df_b)

    media = log_ratio.rolling(window=z_n, min_periods=z_n).mean()
    disp = log_ratio.rolling(window=z_n, min_periods=z_n).std(ddof=0)

    z = (log_ratio - media) / disp.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["disp"] = disp
    out["z"] = z
    out["disp_min"] = disp_min
    out["z_entrada"] = z_entrada
    out["z_salida"] = z_salida
    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, disp_min, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entrada, z_salida, disp_min, hold_max)
    z = ind["z"]
    disp = ind["disp"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    disp_vals = disp.to_numpy()

    valido = (~np.isnan(z_vals)) & (~np.isnan(disp_vals)) & (disp_vals > disp_min)

    entrada_largo_cond = valido & (z_vals < -z_entrada)
    entrada_corto_cond = valido & (z_vals > z_entrada)
    salida_largo_cond = valido & (z_vals > -z_salida)
    salida_corto_cond = valido & (z_vals < z_salida)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 0:
            if entrada_largo_cond[i]:
                posicion = 1
                barras_en_pos = 0
                ent_l[i] = True
            elif entrada_corto_cond[i]:
                posicion = -1
                barras_en_pos = 0
                ent_c[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if salida_largo_cond[i] or barras_en_pos >= hold_max:
                sal_l[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if salida_corto_cond[i] or barras_en_pos >= hold_max:
                sal_c[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo[:] = ent_l
    salidas_largo[:] = sal_l
    entradas_corto[:] = ent_c
    salidas_corto[:] = sal_c

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto