import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_corta": (10, 60, "int"),
    "n_larga": (80, 300, "int"),
    "entry_z": (1.0, 3.5, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "drift_max": (0.2, 1.5, "float"),
}


def _spread_stats(df_a, df_b, n_corta, n_larga):
    d = df_a["close"] - df_b["close"]
    media_corta = d.rolling(window=n_corta, min_periods=n_corta).mean()
    desv_corta = d.rolling(window=n_corta, min_periods=n_corta).std()
    media_larga = d.rolling(window=n_larga, min_periods=n_larga).mean()
    desv_larga = d.rolling(window=n_larga, min_periods=n_larga).std()
    z = (d - media_corta) / desv_corta.replace(0, np.nan)
    return d, media_corta, desv_corta, media_larga, desv_larga, z


def indicators(df_a, df_b, n_corta, n_larga, entry_z, exit_z, drift_max):
    idx = df_a.index

    d, media_corta, desv_corta, media_larga, desv_larga, z = _spread_stats(
        df_a, df_b, n_corta, n_larga
    )

    drift = (media_corta - media_larga).abs()
    drift_limite = drift_max * desv_larga
    filtro_dislocacion = drift < drift_limite

    vol_vivo = (df_a["volume"] > 0) & (df_b["volume"] > 0)

    out = pd.DataFrame(index=idx)
    out["spread"] = d
    out["media_corta"] = media_corta
    out["desv_corta"] = desv_corta
    out["media_larga"] = media_larga
    out["desv_larga"] = desv_larga
    out["z"] = z
    out["drift"] = drift
    out["drift_limite"] = drift_limite
    out["filtro_dislocacion"] = filtro_dislocacion
    out["vol_vivo"] = vol_vivo
    return out


def generate_signals(df_a, df_b, n_corta, n_larga, entry_z, exit_z, drift_max):
    ind = indicators(df_a, df_b, n_corta, n_larga, entry_z, exit_z, drift_max)

    z = ind["z"]
    filtro = ind["filtro_dislocacion"] & ind["vol_vivo"]
    valido = z.notna() & ind["media_larga"].notna() & ind["desv_larga"].notna()

    condicion_barata = (z < -entry_z) & filtro & valido
    condicion_cara = (z > entry_z) & filtro & valido
    condicion_salida = (z.abs() < exit_z) & valido

    entradas_largo = condicion_barata & (~condicion_cara)
    entradas_corto = condicion_cara & (~condicion_barata)

    salidas_largo = condicion_salida.fillna(False)
    salidas_corto = condicion_salida.fillna(False)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto