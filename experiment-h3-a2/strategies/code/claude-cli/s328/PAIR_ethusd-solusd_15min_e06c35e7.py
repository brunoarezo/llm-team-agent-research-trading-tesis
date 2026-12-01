import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _spread_zscore(df_a, df_b, n_z):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # retorno logaritmico acumulado desde n_z barras atras (sin usar datos futuros)
    ret_a = log_a - log_a.shift(n_z)
    ret_b = log_b - log_b.shift(n_z)

    spread = ret_a - ret_b

    media = spread.rolling(window=n_z, min_periods=n_z).mean()
    # se usa la desviacion de las n_z barras cerradas anteriores al spread actual,
    # desplazando la ventana un paso para no incluir el valor presente en su propio z-score
    media_prev = media.shift(1)
    desv_prev = spread.rolling(window=n_z, min_periods=n_z).std().shift(1)

    zscore = (spread - media_prev) / desv_prev
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index.copy())
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["spread"] = spread
    out["media"] = media_prev
    out["desv"] = desv_prev
    out["zscore"] = zscore
    return out


def indicators(df_a, df_b, n_z, z_entrada, z_salida, hold_max):
    ind = _spread_zscore(df_a, df_b, n_z)
    return ind


def generate_signals(df_a, df_b, n_z, z_entrada, z_salida, hold_max):
    ind = _spread_zscore(df_a, df_b, n_z)
    z = ind["zscore"]

    n = len(z)
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy(copy=True)

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi <= -z_entrada:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi >= z_entrada:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= -z_salida or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= z_salida or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo[:] = entradas_largo_arr
    salidas_largo[:] = salidas_largo_arr
    entradas_corto[:] = entradas_corto_arr
    salidas_corto[:] = salidas_corto_arr

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto