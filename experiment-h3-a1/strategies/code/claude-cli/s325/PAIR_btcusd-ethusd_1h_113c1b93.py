import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_entrada": (2.0, 4.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def _common_spread(df_a, df_b, n_z):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    s = np.log(close_b) - np.log(close_a)
    media = s.rolling(window=n_z, min_periods=n_z).mean()
    desv = s.rolling(window=n_z, min_periods=n_z).std()
    z = (s - media) / desv

    return idx, s, media, desv, z


def indicators(df_a, df_b, n_z, z_entrada, z_salida, hold_max):
    idx, s, media, desv, z = _common_spread(df_a, df_b, n_z)

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["z_entrada"] = z_entrada
    out["z_salida"] = z_salida
    out["hold_max"] = hold_max

    return out


def generate_signals(df_a, df_b, n_z, z_entrada, z_salida, hold_max):
    idx, s, media, desv, z = _common_spread(df_a, df_b, n_z)

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            vuelta_centro = abs(zi) < z_salida
            tiempo_agotado = barras_en_pos >= hold_max

            if posicion == 1 and (vuelta_centro or tiempo_agotado):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (vuelta_centro or tiempo_agotado):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto