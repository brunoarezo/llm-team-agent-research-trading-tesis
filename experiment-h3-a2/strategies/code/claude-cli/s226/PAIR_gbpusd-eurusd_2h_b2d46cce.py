import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "asim": (1.0, 1.8, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, n_z, z_entrada, asim, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)
    media = log_spread.rolling(window=n_z, min_periods=n_z).mean()
    desvio = log_spread.rolling(window=n_z, min_periods=n_z).std()
    zscore = (log_spread - media) / desvio.replace(0.0, np.nan)

    z_stop = z_entrada * asim + 1.5

    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = log_spread
    out["media"] = media
    out["desvio"] = desvio
    out["zscore"] = zscore
    out["z_entrada_largo"] = -z_entrada
    out["z_entrada_corto"] = z_entrada * asim
    out["z_salida"] = z_salida
    out["z_stop"] = z_stop
    return out


def generate_signals(df_a, df_b, n_z, z_entrada, asim, z_salida, hold_max):
    ind = indicators(df_a, df_b, n_z, z_entrada, asim, z_salida, hold_max)
    zscore = ind["zscore"]

    z_stop = z_entrada * asim + 1.5

    n = len(zscore)
    entradas_largo = pd.Series(False, index=zscore.index)
    salidas_largo = pd.Series(False, index=zscore.index)
    entradas_corto = pd.Series(False, index=zscore.index)
    salidas_corto = pd.Series(False, index=zscore.index)

    z_prev = zscore.shift(1)

    dislocado_barato = (zscore < -z_entrada) & (z_prev < -z_entrada)
    dislocado_caro = (zscore > z_entrada * asim) & (z_prev > z_entrada * asim)

    valores = zscore.to_numpy()
    barato = dislocado_barato.to_numpy()
    caro = dislocado_caro.to_numpy()

    pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        z = valores[i]

        if np.isnan(z):
            if pos != 0:
                barras_en_pos += 1
            continue

        if pos == 1:
            barras_en_pos += 1
            if abs(z) < z_salida or barras_en_pos >= hold_max or abs(z) > z_stop:
                salidas_largo_arr[i] = True
                pos = 0
                barras_en_pos = 0
        elif pos == -1:
            barras_en_pos += 1
            if abs(z) < z_salida or barras_en_pos >= hold_max or abs(z) > z_stop:
                salidas_corto_arr[i] = True
                pos = 0
                barras_en_pos = 0

        if pos == 0:
            if barato[i]:
                entradas_largo_arr[i] = True
                pos = 1
                barras_en_pos = 0
            elif caro[i]:
                entradas_corto_arr[i] = True
                pos = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=zscore.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=zscore.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=zscore.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=zscore.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto