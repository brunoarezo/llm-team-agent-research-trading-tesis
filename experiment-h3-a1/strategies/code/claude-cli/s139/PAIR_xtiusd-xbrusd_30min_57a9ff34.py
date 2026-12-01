import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hora_ini": (0, 23, "int"),
    "ventana_h": (1, 12, "int"),
}


def _spread_stats(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - media) / desv.replace(0.0, np.nan)
    return spread, media, desv, zscore


def _in_window(index, hora_ini, ventana_h):
    hour = pd.Series(index.hour, index=index)
    delta = (hour - hora_ini) % 24
    return delta < ventana_h


def indicators(df_a, df_b, ventana, entry_z, exit_z, hora_ini, ventana_h):
    spread, media, desv, zscore = _spread_stats(df_a, df_b, ventana)
    ventana_horaria = _in_window(df_a.index, hora_ini, ventana_h)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["hora"] = df_a.index.hour
    out["en_ventana"] = ventana_horaria
    out["entry_z"] = entry_z
    out["exit_z"] = exit_z
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hora_ini, ventana_h):
    spread, media, desv, zscore = _spread_stats(df_a, df_b, ventana)
    en_ventana = _in_window(df_a.index, hora_ini, ventana_h)

    zscore = zscore.fillna(0.0)

    entradas_largo = en_ventana & (zscore < -entry_z)
    entradas_corto = en_ventana & (zscore > entry_z)

    # Fuera de la ventana horaria se cierra de forma incondicional.
    # Dentro de la ventana se cierra cuando el z-score revierte por debajo del umbral de salida.
    salidas_largo = (~en_ventana) | (zscore > -exit_z)
    salidas_corto = (~en_ventana) | (zscore < exit_z)

    # Exclusividad: una entrada nunca puede coincidir con la salida de esa misma dirección.
    salidas_largo = salidas_largo & (~entradas_largo)
    salidas_corto = salidas_corto & (~entradas_corto)

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto