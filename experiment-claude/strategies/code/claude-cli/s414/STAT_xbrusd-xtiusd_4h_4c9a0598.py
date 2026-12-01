import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vent_media": (30, 450, "int"),
    "z_entrada": (1.2, 3.5, "float"),
    "z_salida": (0.0, 0.75, "float"),
    "z_stop": (3.5, 7.0, "float"),
    "sigma_min_rel": (0.4, 1.2, "float"),
}


def indicators(df_a, df_b, vent_media, z_entrada, z_salida, z_stop, sigma_min_rel):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    s = np.log(close_a) - np.log(close_b)

    mu = s.rolling(vent_media).mean().shift(1)
    diff = s - mu
    sigma = diff.rolling(vent_media).std().shift(1)
    sigma_ma = sigma.rolling(vent_media).mean()

    z = (s - mu) / sigma

    out = pd.DataFrame(index=idx)
    out["s"] = s
    out["mu"] = mu
    out["sigma"] = sigma
    out["sigma_ma"] = sigma_ma
    out["z"] = z
    return out


def generate_signals(df_a, df_b, vent_media, z_entrada, z_salida, z_stop, sigma_min_rel):
    ind = indicators(df_a, df_b, vent_media, z_entrada, z_salida, z_stop, sigma_min_rel)
    z = ind["z"]
    sigma = ind["sigma"]
    sigma_ma = ind["sigma_ma"]

    regimen_ok = sigma >= (sigma_min_rel * sigma_ma)

    entradas_largo = (z <= -z_entrada) & regimen_ok
    entradas_corto = (z >= z_entrada) & regimen_ok

    salidas_largo = (z >= -z_salida) | (z <= -z_stop)
    salidas_corto = (z <= z_salida) | (z >= z_stop)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    # Exclusividad: si coinciden entradas opuestas (no debería por construcción
    # de los umbrales, pero se fuerza por seguridad), se descartan ambas.
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto