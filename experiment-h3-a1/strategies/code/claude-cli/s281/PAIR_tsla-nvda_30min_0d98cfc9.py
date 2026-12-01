import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida)
    z = ind["z"]

    idx = df_a.index
    fecha = pd.Series(idx, index=idx).dt.normalize()

    dentro_sesion = pd.Series(True, index=idx)
    for dia, grupo in fecha.groupby(fecha):
        posiciones = grupo.index
        if len(posiciones) >= 2:
            dentro_sesion.loc[posiciones[0]] = False
            dentro_sesion.loc[posiciones[-1]] = False
        else:
            dentro_sesion.loc[posiciones] = False

    ultima_barra_dia = fecha != fecha.shift(-1)

    z_valido = z.notna()

    entradas_largo = (z < -umbral_entrada) & dentro_sesion & z_valido
    entradas_corto = (z > umbral_entrada) & dentro_sesion & z_valido

    salidas_largo = (((z > -umbral_salida) & z_valido) | ultima_barra_dia)
    salidas_corto = (((z < umbral_salida) & z_valido) | ultima_barra_dia)

    entradas_largo = entradas_largo & ~entradas_corto
    entradas_corto = entradas_corto & ~entradas_largo

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto