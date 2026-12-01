import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "n_disp": (2, 12, "int"),
    "k_disp": (1.2, 4.0, "float"),
}


def _sesion_mask(index):
    horas = index.hour
    hora_ini = 7
    hora_fin = 17
    return (horas >= hora_ini) & (horas < hora_fin)


def indicators(df_a, df_b, n_z, z_entrada, z_salida, n_disp, k_disp):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b
    x = np.log(ratio)

    media = x.rolling(window=n_z, min_periods=n_z).mean()
    desv = x.rolling(window=n_z, min_periods=n_z).std(ddof=0)
    z = (x - media) / desv

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()

    ret_a_acum = ret_a.rolling(window=n_disp, min_periods=n_disp).sum()
    ret_b_acum = ret_b.rolling(window=n_disp, min_periods=n_disp).sum()

    signo_opuesto = (np.sign(ret_a_acum) != np.sign(ret_b_acum)) & (ret_a_acum != 0) & (ret_b_acum != 0)

    abs_a = ret_a_acum.abs()
    abs_b = ret_b_acum.abs()
    max_abs = pd.concat([abs_a, abs_b], axis=1).max(axis=1)
    min_abs = pd.concat([abs_a, abs_b], axis=1).min(axis=1)
    ratio_disp = max_abs / min_abs.replace(0, np.nan)

    idiosincratico = signo_opuesto | (ratio_disp > k_disp)
    idiosincratico = idiosincratico.fillna(False)

    en_sesion = pd.Series(_sesion_mask(x.index), index=x.index)

    df = pd.DataFrame(
        {
            "ratio": ratio,
            "log_ratio": x,
            "media": media,
            "desv": desv,
            "z": z,
            "ret_a_acum": ret_a_acum,
            "ret_b_acum": ret_b_acum,
            "ratio_disp": ratio_disp,
            "idiosincratico": idiosincratico,
            "en_sesion": en_sesion,
        },
        index=x.index,
    )

    return df


def generate_signals(df_a, df_b, n_z, z_entrada, z_salida, n_disp, k_disp):
    ind = indicators(df_a, df_b, n_z, z_entrada, z_salida, n_disp, k_disp)

    z = ind["z"]
    idiosincratico = ind["idiosincratico"]
    en_sesion = ind["en_sesion"]

    valido = z.notna() & idiosincratico & en_sesion

    entradas_largo = valido & (z < -z_entrada)
    entradas_corto = valido & (z > z_entrada)

    fin_sesion = en_sesion & (~en_sesion.shift(-0).fillna(False))
    horas = df_a.index.hour
    hora_fin = 17
    salida_por_hora = pd.Series(horas >= hora_fin, index=df_a.index)

    salidas_largo = (z.notna() & (z.abs() < z_salida)) | salida_por_hora
    salidas_corto = (z.notna() & (z.abs() < z_salida)) | salida_por_hora

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto