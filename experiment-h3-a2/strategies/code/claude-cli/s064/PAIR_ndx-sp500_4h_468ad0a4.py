import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_larga": (60, 500, "int"),
    "n_corta": (5, 60, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _preparar(df_a, df_b, n_larga, n_corta):
    idx = df_a.index.intersection(df_b.index).sort_values()
    a = df_a.loc[idx, "close"].astype(float)
    b = df_b.loc[idx, "close"].astype(float)

    r = np.log(a) - np.log(b)

    media_larga = r.rolling(window=n_larga, min_periods=n_larga).mean()
    std_larga = r.rolling(window=n_larga, min_periods=n_larga).std()
    z = (r - media_larga) / std_larga

    std_corta = r.rolling(window=n_corta, min_periods=n_corta).std()
    std_corta_media_larga = std_corta.rolling(window=n_larga, min_periods=n_larga).mean()
    dispersion_expandida = (std_corta > std_corta_media_larga).astype(float)

    out = pd.DataFrame(
        {
            "r": r,
            "media_larga": media_larga,
            "std_larga": std_larga,
            "z": z,
            "std_corta": std_corta,
            "std_corta_media_larga": std_corta_media_larga,
            "dispersion_expandida": dispersion_expandida,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, n_larga, n_corta, z_in, z_out, hold_max):
    return _preparar(df_a, df_b, n_larga, n_corta)


def generate_signals(df_a, df_b, n_larga, n_corta, z_in, z_out, hold_max):
    ind = _preparar(df_a, df_b, n_larga, n_corta)
    idx = ind.index
    z = ind["z"].to_numpy()
    disp = ind["dispersion_expandida"].to_numpy() > 0.5
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z[i]
        di = disp[i]
        if np.isnan(zi):
            continue

        cond_largo = (zi < -z_in) and di
        cond_corto = (zi > z_in) and di

        if estado == 0:
            if cond_largo and not cond_corto:
                entradas_largo[i] = True
                estado = 1
                barras_en_posicion = 0
            elif cond_corto and not cond_largo:
                entradas_corto[i] = True
                estado = -1
                barras_en_posicion = 0
        elif estado == 1:
            barras_en_posicion += 1
            if abs(zi) < z_out or barras_en_posicion >= hold_max:
                salidas_largo[i] = True
                estado = 0
                barras_en_posicion = 0
        elif estado == -1:
            barras_en_posicion += 1
            if abs(zi) < z_out or barras_en_posicion >= hold_max:
                salidas_corto[i] = True
                estado = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto