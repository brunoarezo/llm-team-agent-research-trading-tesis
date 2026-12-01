import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "disp_k": (1.2, 3.0, "float"),
}


def _spread_stats(df_a, df_b, z_n, disp_k):
    s = np.log(df_a["close"]) - np.log(df_b["close"])
    media = s.rolling(z_n).mean()
    disp = s.rolling(z_n).std()
    z = (s - media) / disp

    disp_n = z_n
    disp_mediana = disp.rolling(disp_n).median()
    regimen_ok = disp < (disp_k * disp_mediana)

    return s, media, disp, z, regimen_ok


def indicators(df_a, df_b, z_n, z_entrada, z_salida, z_stop, disp_k):
    s, media, disp, z, regimen_ok = _spread_stats(df_a, df_b, z_n, disp_k)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["disp"] = disp
    out["z"] = z
    out["disp_mediana"] = disp.rolling(z_n).median()
    out["regimen_ok"] = regimen_ok
    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, z_stop, disp_k):
    s, media, disp, z, regimen_ok = _spread_stats(df_a, df_b, z_n, disp_k)

    z = z.fillna(0.0)
    regimen_ok = regimen_ok.fillna(False)

    entradas_largo = (z < -z_entrada) & regimen_ok
    entradas_corto = (z > z_entrada) & regimen_ok

    # Exclusividad mutua (por construcción ya lo son, se refuerza por seguridad)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_largo = (z > -z_salida) | (z < -z_stop)
    salidas_corto = (z < z_salida) | (z > z_stop)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto