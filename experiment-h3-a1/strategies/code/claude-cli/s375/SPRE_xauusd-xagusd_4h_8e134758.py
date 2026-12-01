import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_media": (20, 200, "int"),
    "n_largo": (100, 500, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "mult_vol": (1.2, 3.0, "float"),
}


def indicators(df_a, df_b, n_media, n_largo, z_entrada, z_salida, mult_vol):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=n_media, min_periods=n_media).mean()
    desvio = spread.rolling(window=n_media, min_periods=n_media).std()

    z = (spread - media) / desvio

    mediana_vol = desvio.rolling(window=n_largo, min_periods=n_largo).median()
    vol_normal = desvio <= (mult_vol * mediana_vol)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    out["mediana_vol"] = mediana_vol
    out["vol_normal"] = vol_normal

    return out


def generate_signals(df_a, df_b, n_media, n_largo, z_entrada, z_salida, mult_vol):
    ind = indicators(df_a, df_b, n_media, n_largo, z_entrada, z_salida, mult_vol)

    z = ind["z"]
    vol_normal = ind["vol_normal"]

    valido = z.notna() & vol_normal.notna() & vol_normal

    entradas_largo = valido & (z < -z_entrada)
    entradas_corto = valido & (z > z_entrada)

    salidas_largo = z.notna() & (z >= -z_salida)
    salidas_corto = z.notna() & (z <= z_salida)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto