import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "n_disloc": (2, 15, "int"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_exit, n_disloc, hold_max):
    # df_a = eurusd, df_b = usdchf
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # s_t = log(eurusd) + log(usdchf)  (log-producto, ancla eurchf)
    s = log_a + log_b

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    sigma = s.rolling(window=ventana, min_periods=ventana).std()
    z = (s - media) / sigma

    # retornos de n_disloc barras cerradas por pata, para medir asimetria
    ret_a = log_a.diff(n_disloc)
    ret_b = log_b.diff(n_disloc)

    asim_a_domina = ret_a.abs() > 2.0 * ret_b.abs()
    asim_b_domina = ret_b.abs() > 2.0 * ret_a.abs()
    asimetria = (asim_a_domina | asim_b_domina).astype(float)

    df = pd.DataFrame(
        {
            "s": s,
            "media_s": media,
            "sigma_s": sigma,
            "z": z,
            "ret_a_n": ret_a,
            "ret_b_n": ret_b,
            "asimetria": asimetria,
        },
        index=df_a.index,
    )
    return df


def generate_signals(df_a, df_b, ventana, umbral_z, z_exit, n_disloc, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_exit, n_disloc, hold_max)

    z = ind["z"]
    asimetria_ok = ind["asimetria"] > 0.5

    barato = (z < -umbral_z) & asimetria_ok   # spread barato -> largo spread
    caro = (z > umbral_z) & asimetria_ok      # spread caro -> corto spread

    idx = df_a.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    barato_vals = barato.to_numpy()
    caro_vals = caro.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(len(idx)):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            if barato_vals[i]:
                entradas_largo.iat[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_vals[i]:
                entradas_corto.iat[i] = True
                posicion = -1
                barras_en_pos = 0

        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_exit or barras_en_pos >= hold_max:
                salidas_largo.iat[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_exit or barras_en_pos >= hold_max:
                salidas_corto.iat[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto