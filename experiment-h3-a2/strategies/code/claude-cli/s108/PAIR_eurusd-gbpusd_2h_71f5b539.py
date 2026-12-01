import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_larga": (60, 400, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "choque_n": (2, 20, "int"),
    "choque_min": (0.3, 2.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana_larga, z_entrada, choque_n, choque_min, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx).astype(float).copy()
    close_b = df_b["close"].reindex(idx).astype(float).copy()

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(window=ventana_larga, min_periods=ventana_larga).mean()
    sigma = r.rolling(window=ventana_larga, min_periods=ventana_larga).std()
    d = r - media

    r_prev = r.shift(choque_n)
    dislocacion = (r - r_prev).abs()
    umbral_dislocacion = choque_min * sigma

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["media"] = media
    out["sigma"] = sigma
    out["d"] = d
    out["dislocacion"] = dislocacion
    out["umbral_dislocacion"] = umbral_dislocacion
    return out


def generate_signals(df_a, df_b, ventana_larga, z_entrada, choque_n, choque_min, hold_max):
    ind = indicators(df_a, df_b, ventana_larga, z_entrada, choque_n, choque_min, hold_max)
    idx = ind.index
    n = len(idx)

    d = ind["d"].to_numpy(copy=True)
    sigma = ind["sigma"].to_numpy(copy=True)
    dislocacion = ind["dislocacion"].to_numpy(copy=True)
    umbral_dislocacion = ind["umbral_dislocacion"].to_numpy(copy=True)

    valido = (
        ~np.isnan(d)
        & ~np.isnan(sigma)
        & ~np.isnan(dislocacion)
        & ~np.isnan(umbral_dislocacion)
    )

    barato = valido & (d < -z_entrada * sigma) & (dislocacion > umbral_dislocacion)
    caro = valido & (d > z_entrada * sigma) & (dislocacion > umbral_dislocacion)

    d_prev = np.empty(n, dtype=float)
    d_prev[0] = np.nan
    d_prev[1:] = d[:-1]
    cruce_cero = (
        valido
        & ~np.isnan(d_prev)
        & (np.sign(d) != np.sign(d_prev))
        & (np.sign(d_prev) != 0)
    )

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 sin posicion, 1 largo, -1 corto
    barras_en_pos = 0

    for i in range(n):
        exited_this_bar = False

        if posicion == 1:
            barras_en_pos += 1
            if cruce_cero[i] or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
                exited_this_bar = True
        elif posicion == -1:
            barras_en_pos += 1
            if cruce_cero[i] or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0
                exited_this_bar = True

        if posicion == 0 and not exited_this_bar:
            if barato[i]:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro[i]:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto