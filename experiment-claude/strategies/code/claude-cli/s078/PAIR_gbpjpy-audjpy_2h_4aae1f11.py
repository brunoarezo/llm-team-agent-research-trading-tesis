import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def _log_ratio_zscore(df_a, df_b, ventana):
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    zscore = (log_ratio - media) / desv.replace(0.0, np.nan)
    return log_ratio, media, desv, zscore


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    log_ratio, media, desv, zscore = _log_ratio_zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    _, _, _, zscore = _log_ratio_zscore(df_a, df_b, ventana)

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        z = z_vals[i]

        if np.isnan(z):
            continue

        if posicion == 0:
            if z <= -umbral_entrada:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif z >= umbral_entrada:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if posicion == 1:
                if abs(z) <= umbral_salida or barras_en_posicion >= hold_max:
                    salidas_largo_arr[i] = True
                    posicion = 0
                    barras_en_posicion = 0
            elif posicion == -1:
                if abs(z) <= umbral_salida or barras_en_posicion >= hold_max:
                    salidas_corto_arr[i] = True
                    posicion = 0
                    barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto