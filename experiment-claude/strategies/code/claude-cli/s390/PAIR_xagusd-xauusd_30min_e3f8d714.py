import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "salida_z": (0.0, 1.5, "float"),
    "corr_min": (0.3, 0.9, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_z, salida_z, corr_min, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)

    media = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desvio = log_ratio.rolling(window=ventana_z, min_periods=ventana_z).std()

    zscore = (log_ratio - media) / desvio

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()
    corr = ret_a.rolling(window=ventana_z, min_periods=ventana_z).corr(ret_b)

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desvio"] = desvio
    out["zscore"] = zscore
    out["corr"] = corr

    return out


def generate_signals(df_a, df_b, ventana_z, umbral_z, salida_z, corr_min, hold_max):
    ind = indicators(df_a, df_b, ventana_z, umbral_z, salida_z, corr_min, hold_max)

    zscore = ind["zscore"]
    corr = ind["corr"]

    valido = zscore.notna() & corr.notna()

    entradas_largo = valido & (zscore < -umbral_z) & (corr > corr_min)
    entradas_corto = valido & (zscore > umbral_z) & (corr > corr_min)

    # Asegurar exclusividad por si algún borde numérico coincidiera
    entradas_corto = entradas_corto & ~entradas_largo

    salidas_largo = valido & (zscore > -salida_z)
    salidas_corto = valido & (zscore < salida_z)

    n = len(zscore)
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_largo_arr = salidas_largo.to_numpy()
    salidas_corto_arr = salidas_corto.to_numpy()

    final_entradas_largo = np.zeros(n, dtype=bool)
    final_salidas_largo = np.zeros(n, dtype=bool)
    final_entradas_corto = np.zeros(n, dtype=bool)
    final_salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo, -1 = corto
    barras_en_pos = 0

    for i in range(n):
        if posicion == 0:
            if entradas_largo_arr[i]:
                final_entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                final_entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if salidas_largo_arr[i] or barras_en_pos >= hold_max:
                final_salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if salidas_corto_arr[i] or barras_en_pos >= hold_max:
                final_salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    idx = zscore.index
    return (
        pd.Series(final_entradas_largo, index=idx),
        pd.Series(final_salidas_largo, index=idx),
        pd.Series(final_entradas_corto, index=idx),
        pd.Series(final_salidas_corto, index=idx),
    )