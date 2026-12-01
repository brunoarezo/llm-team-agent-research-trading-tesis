import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (20, 200, "int"),
    "k_z": (1.0, 3.0, "float"),
    "k_salida": (0.1, 1.0, "float"),
    "n_filtro": (30, 300, "int"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, n_media, k_z, k_salida, n_filtro, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=n_media, min_periods=n_media).mean()
    desv = spread.rolling(window=n_media, min_periods=n_media).std()
    z = (spread - media) / desv

    desv_mediana = desv.rolling(window=n_filtro, min_periods=n_filtro).median()
    filtro_vol = desv > desv_mediana

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["filtro_vol"] = filtro_vol

    return out


def generate_signals(df_a, df_b, n_media, k_z, k_salida, n_filtro, hold_max):
    ind = indicators(df_a, df_b, n_media, k_z, k_salida, n_filtro, hold_max)
    z = ind["z"]
    filtro_vol = ind["filtro_vol"]

    n = len(ind)
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    filtro_vals = filtro_vol.to_numpy()

    en_largo = np.zeros(n, dtype=bool)
    en_corto = np.zeros(n, dtype=bool)
    salir_largo = np.zeros(n, dtype=bool)
    entrar_largo = np.zeros(n, dtype=bool)
    salir_corto = np.zeros(n, dtype=bool)
    entrar_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]

        if np.isnan(zi) or not np.isfinite(zi):
            valido = False
        else:
            valido = True

        if posicion == 1:
            barras_en_pos += 1
            if valido and (abs(zi) < k_salida or barras_en_pos >= hold_max):
                salir_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if valido and (abs(zi) < k_salida or barras_en_pos >= hold_max):
                salir_corto[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0 and valido and fi:
            if zi < -k_z:
                entrar_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > k_z:
                entrar_corto[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entrar_largo, index=idx)
    salidas_largo = pd.Series(salir_largo, index=idx)
    entradas_corto = pd.Series(entrar_corto, index=idx)
    salidas_corto = pd.Series(salir_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto