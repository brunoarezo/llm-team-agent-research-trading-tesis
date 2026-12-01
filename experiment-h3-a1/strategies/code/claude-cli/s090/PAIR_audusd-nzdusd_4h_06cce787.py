import pandas as pd
import numpy as np


PARAM_SPACE = {
    "n_med": (30, 150, "int"),      # ventana de la mediana móvil ancla del spread
    "n_vol": (5, 40, "int"),        # ventana para la volatilidad de las diferencias del spread
    "k_entrada": (1.0, 3.0, "float"),   # umbral de z-score para abrir posición
    "k_salida": (0.1, 1.0, "float"),    # umbral de z-score para cerrar posición
    "hold_max": (10, 80, "int"),    # barras máximas en posición antes de forzar salida
}


def _spread_z(df_a, df_b, n_med, n_vol):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx, "close"].astype(float)
    b = df_b.loc[idx, "close"].astype(float)

    s = np.log(a) - np.log(b)
    mediana = s.rolling(window=n_med, min_periods=n_med).median()
    d = s - mediana

    diffs = s.diff()
    sigma = diffs.rolling(window=n_vol, min_periods=n_vol).std() * np.sqrt(n_vol)
    sigma_safe = sigma.replace(0.0, np.nan)

    z = d / sigma_safe

    return idx, s, mediana, d, sigma, z


def indicators(df_a, df_b, n_med, n_vol, k_entrada, k_salida, hold_max):
    idx, s, mediana, d, sigma, z = _spread_z(df_a, df_b, n_med, n_vol)

    out = pd.DataFrame(
        {
            "spread": s,
            "mediana": mediana,
            "desvio": d,
            "sigma": sigma,
            "z": z,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, n_med, n_vol, k_entrada, k_salida, hold_max):
    idx, s, mediana, d, sigma, z = _spread_z(df_a, df_b, n_med, n_vol)

    z_vals = z.to_numpy()
    n = len(z_vals)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -k_entrada:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > k_entrada:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < k_salida or bars_in_pos >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < k_salida or bars_in_pos >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto