import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "salida_h": (4, 40, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, salida_h):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desvio = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (log_ratio - media) / desvio.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, salida_h):
    ind = indicators(df_a, df_b, ventana, umbral_z, salida_h)
    z = ind["z"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_prev = z.shift(1)

    cruza_cero_desde_abajo = (z_prev < 0) & (z >= 0)
    cruza_cero_desde_arriba = (z_prev > 0) & (z <= 0)

    entra_largo_bruto = z < -umbral_z
    entra_corto_bruto = z > umbral_z

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values
    salida_largo_arr = cruza_cero_desde_arriba.values
    salida_corto_arr = cruza_cero_desde_abajo.values
    entra_largo_arr = entra_largo_bruto.values
    entra_corto_arr = entra_corto_bruto.values

    e_largo = np.zeros(n, dtype=bool)
    s_largo = np.zeros(n, dtype=bool)
    e_corto = np.zeros(n, dtype=bool)
    s_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        if np.isnan(z_vals[i]):
            continue

        if en_largo:
            barras_en_pos += 1
            if salida_largo_arr[i] or barras_en_pos >= salida_h:
                s_largo[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if salida_corto_arr[i] or barras_en_pos >= salida_h:
                s_corto[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entra_largo_arr[i]:
                e_largo[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entra_corto_arr[i]:
                e_corto[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(e_largo, index=idx)
    salidas_largo = pd.Series(s_largo, index=idx)
    entradas_corto = pd.Series(e_corto, index=idx)
    salidas_corto = pd.Series(s_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto