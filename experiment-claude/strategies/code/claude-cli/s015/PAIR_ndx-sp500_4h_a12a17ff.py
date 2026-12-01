import pandas as pd
import numpy as np

PARAM_SPACE = {
    "d": (2, 12, "int"),                     # barras para medir la divergencia reciente g
    "w": (20, 200, "int"),                   # ventana para la desviacion tipica de g (sigma_g)
    "umbral_z": (1.0, 3.0, "float"),         # umbral de entrada en desviaciones tipicas
    "factor_concentracion": (1.2, 3.2, "float"),  # cuanto debe superar |g| reciente a |g| previo
    "t": (5, 60, "int"),                     # barras maximas en posicion antes de salir por tiempo
}


def _align(df_a, df_b):
    common_idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a["close"].reindex(common_idx)
    close_b = df_b["close"].reindex(common_idx)
    return common_idx, close_a, close_b


def indicators(df_a, df_b, d, w, umbral_z, factor_concentracion, t):
    common_idx, close_a, close_b = _align(df_a, df_b)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # retorno log de cada indice sobre las ultimas d barras cerradas
    r_a = log_a - log_a.shift(d)
    r_b = log_b - log_b.shift(d)
    g = r_a - r_b

    # volatilidad reciente de la divergencia
    sigma_g = g.rolling(window=w, min_periods=w).std()

    # divergencia del bloque de 3*d barras inmediatamente anterior a las d actuales
    r_a_prior = log_a.shift(d) - log_a.shift(d + 3 * d)
    r_b_prior = log_b.shift(d) - log_b.shift(d + 3 * d)
    g_prior = r_a_prior - r_b_prior

    concentration_ratio = g.abs() / g_prior.abs()

    z_score = g / sigma_g
    banda_superior = umbral_z * sigma_g
    banda_inferior = -umbral_z * sigma_g
    banda_salida = 0.3 * umbral_z * sigma_g

    out = pd.DataFrame(
        {
            "r_a": r_a,
            "r_b": r_b,
            "g": g,
            "g_prior": g_prior,
            "sigma_g": sigma_g,
            "z_score": z_score,
            "concentration_ratio": concentration_ratio,
            "banda_superior": banda_superior,
            "banda_inferior": banda_inferior,
            "banda_salida": banda_salida,
        },
        index=common_idx,
    )
    return out


def generate_signals(df_a, df_b, d, w, umbral_z, factor_concentracion, t):
    ind = indicators(df_a, df_b, d, w, umbral_z, factor_concentracion, t)

    g = ind["g"].to_numpy()
    sigma_g = ind["sigma_g"].to_numpy()
    concentration_ratio = ind["concentration_ratio"].to_numpy()

    n = len(g)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    for i in range(n):
        gi = g[i]
        sgi = sigma_g[i]
        cri = concentration_ratio[i]

        if np.isnan(gi) or np.isnan(sgi) or sgi == 0 or np.isnan(cri):
            continue

        if position == 0:
            barato = (gi < -umbral_z * sgi) and (cri >= factor_concentracion)
            caro = (gi > umbral_z * sgi) and (cri >= factor_concentracion)
            if barato and not caro:
                entradas_largo[i] = True
                position = 1
                entry_bar = i
            elif caro and not barato:
                entradas_corto[i] = True
                position = -1
                entry_bar = i

        elif position == 1:
            revertido = abs(gi) < 0.3 * umbral_z * sgi
            expirado = (i - entry_bar) >= t
            if revertido or expirado:
                salidas_largo[i] = True
                position = 0
                entry_bar = -1

        elif position == -1:
            revertido = abs(gi) < 0.3 * umbral_z * sgi
            expirado = (i - entry_bar) >= t
            if revertido or expirado:
                salidas_corto[i] = True
                position = 0
                entry_bar = -1

    idx = ind.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )