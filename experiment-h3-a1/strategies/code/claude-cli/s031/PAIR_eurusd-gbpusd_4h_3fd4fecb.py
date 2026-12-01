import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_media": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, n_media, z_entrada, z_salida, z_stop, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    n_media_i = int(n_media)

    s = np.log(close_a) - np.log(close_b)
    mu = s.rolling(window=n_media_i, min_periods=n_media_i).mean()
    sigma = s.rolling(window=n_media_i, min_periods=n_media_i).std()
    z = (s - mu) / sigma

    sigma_mediana = sigma.rolling(window=n_media_i, min_periods=n_media_i).median()

    out = pd.DataFrame(index=idx)
    out["s"] = s
    out["mu"] = mu
    out["sigma"] = sigma
    out["z"] = z
    out["sigma_mediana"] = sigma_mediana
    return out


def generate_signals(df_a, df_b, n_media, z_entrada, z_salida, z_stop, hold_max):
    ind = indicators(df_a, df_b, n_media, z_entrada, z_salida, z_stop, hold_max)
    idx = ind.index

    z = ind["z"]
    sigma = ind["sigma"]
    sigma_mediana = ind["sigma_mediana"]

    sigma_min = 0.5
    filtro_valido = (sigma > sigma_min * sigma_mediana) & z.notna() & sigma_mediana.notna()

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    hold_max_i = int(hold_max)

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_posicion = 0

    z_vals = z.to_numpy()
    filtro_vals = filtro_valido.to_numpy()

    for i in range(len(idx)):
        zi = z_vals[i]
        valido = filtro_vals[i]

        if posicion == 0:
            if valido and not np.isnan(zi):
                if zi < -z_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zi > z_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = False

            if not np.isnan(zi):
                if abs(zi) < z_salida:
                    salir = True
                elif posicion == 1 and zi > z_stop:
                    salir = True
                elif posicion == -1 and zi < -z_stop:
                    salir = True

            if not salir and barras_en_posicion >= hold_max_i:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto