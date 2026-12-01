import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ancla": (300, 900, "int"),
    "n_choque": (3, 12, "int"),
    "z_entrada": (1.2, 3.0, "float"),
    "d_choque": (0.3, 1.5, "float"),
    "z_salida": (0.1, 0.8, "float"),
}


def indicators(df_a, df_b, n_ancla, n_choque, z_entrada, d_choque, z_salida):
    close_a = df_a["close"]
    close_b = df_b["close"]

    norm_a = close_a / close_a.iloc[0]
    norm_b = close_b / close_b.iloc[0]

    ratio = norm_a / norm_b

    media = ratio.rolling(window=n_ancla, min_periods=n_ancla).mean()
    desv = ratio.rolling(window=n_ancla, min_periods=n_ancla).std()

    z = (ratio - media) / desv

    z_cambio = z - z.shift(n_choque)

    out = pd.DataFrame(index=df_a.index)
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["ratio"] = ratio
    out["media_ancla"] = media
    out["desv_ancla"] = desv
    out["z"] = z
    out["z_cambio"] = z_cambio

    return out


def generate_signals(df_a, df_b, n_ancla, n_choque, z_entrada, d_choque, z_salida):
    ind = indicators(df_a, df_b, n_ancla, n_choque, z_entrada, d_choque, z_salida)

    z = ind["z"]
    z_cambio = ind["z_cambio"]

    valido = z.notna() & z_cambio.notna()

    spread_barato = valido & (z < -z_entrada) & (z_cambio < -d_choque)
    spread_caro = valido & (z > z_entrada) & (z_cambio > d_choque)

    entradas_largo = spread_barato & ~spread_caro
    entradas_corto = spread_caro & ~spread_barato

    salidas_largo = valido & (z.abs() <= z_salida)
    salidas_corto = salidas_largo.copy()

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto