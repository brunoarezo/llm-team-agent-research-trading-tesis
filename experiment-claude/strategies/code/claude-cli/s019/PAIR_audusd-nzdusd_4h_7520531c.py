import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "k_entrada": (1.0, 3.0, "float"),
    "k_salida": (0.0, 1.5, "float"),
    "k_stop": (2.5, 5.0, "float"),
}


def _spread(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)
    spread = np.log(close_a) - np.log(close_b)
    return spread, idx


def indicators(df_a, df_b, ventana, k_entrada, k_salida, k_stop):
    spread, idx = _spread(df_a, df_b)

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    desviacion_segura = desviacion.replace(0.0, np.nan)
    zscore = (spread - media) / desviacion_segura

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = zscore
    out["umbral_entrada_sup"] = k_entrada
    out["umbral_entrada_inf"] = -k_entrada
    out["umbral_salida_sup"] = k_salida
    out["umbral_salida_inf"] = -k_salida
    out["umbral_stop_sup"] = k_stop
    out["umbral_stop_inf"] = -k_stop

    # Reindexado al marco de referencia (df_a) para que quede alineado con
    # los datos originales; las barras fuera de la intersección quedan NaN.
    out = out.reindex(df_a.index)
    return out


def generate_signals(df_a, df_b, ventana, k_entrada, k_salida, k_stop):
    ind = indicators(df_a, df_b, ventana, k_entrada, k_salida, k_stop)
    z = ind["zscore"]

    n = len(z)
    z_vals = z.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi <= -k_entrada:
                entradas_largo_arr[i] = True
                posicion = 1
            elif zi >= k_entrada:
                entradas_corto_arr[i] = True
                posicion = -1

        elif posicion == 1:
            # Salida por stop: el spread se ha ido aún más en contra.
            # Salida por objetivo: el spread ha revertido hacia el centro.
            if zi <= -k_stop or zi >= -k_salida:
                salidas_largo_arr[i] = True
                posicion = 0

        elif posicion == -1:
            if zi >= k_stop or zi <= k_salida:
                salidas_corto_arr[i] = True
                posicion = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=z.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=z.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=z.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto