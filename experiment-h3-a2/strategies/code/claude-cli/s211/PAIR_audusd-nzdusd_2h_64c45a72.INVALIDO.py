import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "min_disp": (0.0005, 0.02, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, min_disp, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std()
    residuo = spread - media
    dispersion = residuo.rolling(window=ventana, min_periods=ventana).std()

    sigma_safe = sigma.replace(0.0, np.nan)
    z = residuo / sigma_safe

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "sigma": sigma,
            "residuo": residuo,
            "dispersion": dispersion,
            "z": z,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, min_disp, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, min_disp, hold_max)
    idx = ind.index
    n = len(idx)

    z_vals = ind["z"].to_numpy()
    disp_vals = ind["dispersion"].to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    state = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        di = disp_vals[i]

        if np.isnan(zi) or np.isnan(di):
            continue

        if state == 0:
            # Spread barato y con recorrido suficiente -> largo el spread
            if zi < -z_entrada and di > min_disp:
                entradas_largo[i] = True
                state = 1
                bars_in_pos = 0
            # Spread caro y con recorrido suficiente -> corto el spread
            elif zi > z_entrada and di > min_disp:
                entradas_corto[i] = True
                state = -1
                bars_in_pos = 0

        elif state == 1:
            bars_in_pos += 1
            if zi >= -z_salida or bars_in_pos >= hold_max:
                salidas_largo[i] = True
                state = 0
                bars_in_pos = 0

        elif state == -1:
            bars_in_pos += 1
            if zi <= z_salida or bars_in_pos >= hold_max:
                salidas_corto[i] = True
                state = 0
                bars_in_pos = 0

    entradas_largo_s = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo_s = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto_s = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto_s = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    full_idx = df_a.index
    entradas_largo_s = entradas_largo_s.reindex(full_idx, fill_value=False)
    salidas_largo_s = salidas_largo_s.reindex(full_idx, fill_value=False)
    entradas_corto_s = entradas_corto_s.reindex(full_idx, fill_value=False)
    salidas_corto_s = salidas_corto_s.reindex(full_idx, fill_value=False)

    return entradas_largo_s, salidas_largo_s, entradas_corto_s, salidas_corto_s