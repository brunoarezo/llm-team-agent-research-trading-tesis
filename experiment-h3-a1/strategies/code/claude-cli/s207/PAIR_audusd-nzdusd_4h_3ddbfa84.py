import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (60, 400, "int"),
    "lookback_lento": (80, 500, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "pendiente_max": (0.0005, 0.01, "float"),
}


def _spread_stats(df_a, df_b, lookback, lookback_lento):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=lookback, min_periods=lookback).mean()
    desv = spread.rolling(window=lookback, min_periods=lookback).std()

    media_lenta = spread.rolling(window=lookback_lento, min_periods=lookback_lento).mean()
    pendiente = media_lenta.diff().abs() / media_lenta.abs()

    z = (spread - media) / desv

    return spread, media, desv, z, media_lenta, pendiente


def indicators(df_a, df_b, lookback, lookback_lento, umbral_z, z_salida, pendiente_max):
    spread, media, desv, z, media_lenta, pendiente = _spread_stats(
        df_a, df_b, lookback, lookback_lento
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["media_lenta"] = media_lenta
    out["pendiente"] = pendiente
    out["plano"] = pendiente < pendiente_max
    return out


def generate_signals(df_a, df_b, lookback, lookback_lento, umbral_z, z_salida, pendiente_max):
    spread, media, desv, z, media_lenta, pendiente = _spread_stats(
        df_a, df_b, lookback, lookback_lento
    )

    valido = z.notna() & pendiente.notna()
    plano = (pendiente < pendiente_max) & valido

    entradas_largo = (z < -umbral_z) & plano
    entradas_corto = (z > umbral_z) & plano

    dentro_banda = z.abs() < z_salida
    salidas_largo = dentro_banda & valido
    salidas_corto = dentro_banda & valido

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    # Garantizar exclusividad: si por algún borde coinciden largo y corto,
    # se descartan ambas señales de entrada en esa barra.
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto