import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.5, "float"),
    "hora_inicio_asia": (0, 8, "int"),
    "hora_inicio_londres": (6, 12, "int"),
}


def _log_spread(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    return log_a - log_b


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida,
                hora_inicio_asia, hora_inicio_londres):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    spread = _log_spread(df_a, df_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desv.replace(0.0, np.nan)

    horas = pd.Series(idx.hour, index=idx)

    if hora_inicio_asia < hora_inicio_londres:
        en_sesion_asia = (horas >= hora_inicio_asia) & (horas < hora_inicio_londres)
    else:
        # ventana que cruza medianoche
        en_sesion_asia = (horas >= hora_inicio_asia) | (horas < hora_inicio_londres)

    en_apertura_londres = (horas == hora_inicio_londres)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["en_sesion_asia"] = en_sesion_asia
    out["en_apertura_londres"] = en_apertura_londres

    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida,
                      hora_inicio_asia, hora_inicio_londres):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida,
                      hora_inicio_asia, hora_inicio_londres)

    idx = ind.index
    z = ind["z"]
    en_asia = ind["en_sesion_asia"]
    en_londres = ind["en_apertura_londres"]

    z_valido = z.notna()

    entradas_largo = (z < -umbral_z_entrada) & en_asia & z_valido
    entradas_corto = (z > umbral_z_entrada) & en_asia & z_valido

    # Nunca ambas a la vez (excluyentes por construcción, umbral_z_entrada > 0)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    reversion = z.abs() <= umbral_z_salida
    reversion = reversion & z_valido

    salidas_largo = en_londres | reversion
    salidas_corto = en_londres | reversion

    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)
    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto