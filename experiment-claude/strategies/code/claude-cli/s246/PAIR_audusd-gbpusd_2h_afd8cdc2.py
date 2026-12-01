import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "pend_max": (0.001, 0.05, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, z_n, z_entrada, z_salida, pend_max, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=z_n, min_periods=z_n).mean()
    desv = log_ratio.rolling(window=z_n, min_periods=z_n).std(ddof=0)
    z = (log_ratio - media) / desv

    x_idx = pd.Series(np.arange(len(log_ratio)), index=log_ratio.index, dtype=float)

    def _pendiente(vals):
        n = len(vals)
        if n < 2:
            return np.nan
        x = np.arange(n, dtype=float)
        x_mean = x.mean()
        y_mean = vals.mean()
        num = ((x - x_mean) * (vals - y_mean)).sum()
        den = ((x - x_mean) ** 2).sum()
        if den == 0:
            return np.nan
        return num / den

    pendiente = log_ratio.rolling(window=z_n, min_periods=z_n).apply(_pendiente, raw=True)

    denom = desv.replace(0, np.nan)
    pendiente_norm = pendiente / denom

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desv": desv,
            "z": z,
            "pendiente_norm": pendiente_norm,
        },
        index=log_ratio.index,
    )
    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, pend_max, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entrada, z_salida, pend_max, hold_max)
    z = ind["z"]
    pendiente_norm = ind["pendiente_norm"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    pend_vals = pendiente_norm.to_numpy()

    valido = ~np.isnan(z_vals) & ~np.isnan(pend_vals)

    sin_tendencia = np.zeros(n, dtype=bool)
    sin_tendencia[valido] = np.abs(pend_vals[valido]) < pend_max

    cond_entrada_largo = np.zeros(n, dtype=bool)
    cond_entrada_corto = np.zeros(n, dtype=bool)
    cond_salida_largo = np.zeros(n, dtype=bool)
    cond_salida_corto = np.zeros(n, dtype=bool)

    cond_entrada_largo[valido] = (z_vals[valido] < -z_entrada) & sin_tendencia[valido]
    cond_entrada_corto[valido] = (z_vals[valido] > z_entrada) & sin_tendencia[valido]
    cond_salida_largo[valido] = z_vals[valido] > -z_salida
    cond_salida_corto[valido] = z_vals[valido] < z_salida

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valido[i]:
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if cond_entrada_largo[i]:
                posicion = 1
                barras_en_pos = 0
                entradas_largo_arr[i] = True
            elif cond_entrada_corto[i]:
                posicion = -1
                barras_en_pos = 0
                entradas_corto_arr[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if cond_salida_largo[i] or barras_en_pos >= hold_max:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cond_salida_corto[i] or barras_en_pos >= hold_max:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto