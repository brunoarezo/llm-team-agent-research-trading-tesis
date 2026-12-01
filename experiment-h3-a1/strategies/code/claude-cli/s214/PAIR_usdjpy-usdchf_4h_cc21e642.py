import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "vol_win": (10, 80, "int"),
    "vol_mult": (1.2, 3.0, "float"),
}


def _log_ratio(df_a, df_b):
    return np.log(df_a["close"] / df_b["close"])


def indicators(df_a, df_b, z_win, z_entrada, z_salida, vol_win, vol_mult):
    log_ratio = _log_ratio(df_a, df_b)

    media = log_ratio.rolling(window=z_win, min_periods=z_win).mean()
    desv = log_ratio.rolling(window=z_win, min_periods=z_win).std()
    z = (log_ratio - media) / desv

    vol_local = log_ratio.rolling(window=vol_win, min_periods=vol_win).std()
    vol_mediana = vol_local.rolling(window=z_win, min_periods=z_win).median()
    vol_ratio = vol_local / vol_mediana
    regimen_estable = vol_ratio <= vol_mult

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_local"] = vol_local
    out["vol_mediana"] = vol_mediana
    out["vol_ratio"] = vol_ratio
    out["regimen_estable"] = regimen_estable
    return out


def generate_signals(df_a, df_b, z_win, z_entrada, z_salida, vol_win, vol_mult):
    ind = indicators(df_a, df_b, z_win, z_entrada, z_salida, vol_win, vol_mult)

    z = ind["z"]
    estable = ind["regimen_estable"]
    roto = ind["vol_ratio"] > vol_mult

    valido = z.notna() & estable.notna()

    entradas_largo = valido & (z < -z_entrada) & estable
    entradas_corto = valido & (z > z_entrada) & estable

    # exclusividad estricta por seguridad (no deberían solaparse nunca)
    solapado = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solapado
    entradas_corto = entradas_corto & ~solapado

    salidas_largo = (z >= -z_salida) | roto
    salidas_corto = (z <= z_salida) | roto

    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)
    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto