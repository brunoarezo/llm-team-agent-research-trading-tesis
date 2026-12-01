import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 300, "int"),
    "k_banda": (1.5, 4.0, "float"),
    "k_salida": (0.1, 1.2, "float"),
    "hold_max": (20, 300, "int"),
}


def indicators(df_a, df_b, ventana, k_banda, k_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ratio = log_a - log_b
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()

    zscore = (ratio - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["banda_superior"] = k_banda
    out["banda_inferior"] = -k_banda
    out["banda_salida_superior"] = k_salida
    out["banda_salida_inferior"] = -k_salida

    return out


def generate_signals(df_a, df_b, ventana, k_banda, k_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, k_banda, k_salida, hold_max)
    zscore = ind["zscore"].shift(1)

    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valid = zscore.notna()

    cond_entra_largo = z_valid & (zscore < -k_banda)
    cond_entra_corto = z_valid & (zscore > k_banda)
    cond_sale_por_banda_interior = z_valid & (zscore.abs() <= k_salida)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_values = zscore.values
    entra_largo_vals = cond_entra_largo.values
    entra_corto_vals = cond_entra_corto.values
    sale_interior_vals = cond_sale_por_banda_interior.values
    valid_vals = z_valid.values

    entradas_largo_arr = np.zeros(len(idx), dtype=bool)
    salidas_largo_arr = np.zeros(len(idx), dtype=bool)
    entradas_corto_arr = np.zeros(len(idx), dtype=bool)
    salidas_corto_arr = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if not valid_vals[i]:
            continue

        if posicion == 0:
            if entra_largo_vals[i]:
                posicion = 1
                barras_en_pos = 1
                entradas_largo_arr[i] = True
            elif entra_corto_vals[i]:
                posicion = -1
                barras_en_pos = 1
                entradas_corto_arr[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if sale_interior_vals[i] or barras_en_pos > hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if sale_interior_vals[i] or barras_en_pos > hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto