import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hora_ini": (8, 16, "int"),
    "hora_fin": (13, 21, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hora_ini, hora_fin):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    diff = log_a - log_b

    media = diff.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = diff.rolling(window=ventana, min_periods=ventana).std()
    z = (diff - media) / desviacion

    hora = pd.Series(idx.hour, index=idx)
    if hora_ini <= hora_fin:
        en_horario = (hora >= hora_ini) & (hora <= hora_fin)
    else:
        en_horario = (hora >= hora_ini) | (hora <= hora_fin)

    out = pd.DataFrame(
        {
            "diff": diff,
            "media": media,
            "desviacion": desviacion,
            "z": z,
            "hora": hora,
            "en_horario": en_horario,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hora_ini, hora_fin):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hora_ini, hora_fin)
    z = ind["z"]
    en_horario = ind["en_horario"]
    valid = z.notna()

    entradas_largo = valid & en_horario & (z < -umbral_entrada)
    entradas_corto = valid & en_horario & (z > umbral_entrada)

    salidas_largo = valid & (z < 0) & ((z >= -umbral_salida) | (~en_horario))
    salidas_corto = valid & (z >= 0) & ((z <= umbral_salida) | (~en_horario))

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto