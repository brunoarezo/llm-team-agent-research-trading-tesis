import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    # df_a = eurusd, df_b = usdchf
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    p = log_a + log_b  # log-producto ~ log(eurchf) implícito

    media = p.rolling(window=ventana, min_periods=ventana).mean()
    sigma = p.rolling(window=ventana, min_periods=ventana).std()
    z = (p - media) / sigma

    out = pd.DataFrame(index=p.index)
    out["p"] = p
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["banda_entrada_sup"] = z_entrada
    out["banda_entrada_inf"] = -z_entrada
    out["banda_salida"] = z_salida
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    idx = z.index
    n = len(idx)

    z_vals = z.to_numpy()
    z_prev_vals = z_prev.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    # cruces de umbral usando solo z_t y z_{t-1} (sin lookahead)
    cruce_barato = (z_vals < -z_entrada) & (z_prev_vals >= -z_entrada)
    cruce_caro = (z_vals > z_entrada) & (z_prev_vals <= z_entrada)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if cruce_barato[i]:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif cruce_caro[i]:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            salir_por_reversion = abs(zi) < z_salida
            salir_por_tiempo = bars_in_pos >= hold_max
            if salir_por_reversion or salir_por_tiempo:
                if position == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )