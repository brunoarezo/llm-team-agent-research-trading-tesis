import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 400, "int"),
    "umbral_z": (1.0, 3.5, "float"),
    "umbral_salida": (0.1, 0.8, "float"),
    "ventana_asimetria": (2, 12, "int"),
    "ratio_asimetria": (1.3, 3.5, "float"),
}


def _log_spread(df_a, df_b):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)
    return np.log(close_a) - np.log(close_b)


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, ventana_asimetria, ratio_asimetria):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx).astype(float)
    close_b = df_b["close"].reindex(idx).astype(float)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desv.replace(0.0, np.nan)

    # Retornos por pata en ventana corta (sin usar información futura)
    ret_a = np.log(close_a) - np.log(close_a.shift(ventana_asimetria))
    ret_b = np.log(close_b) - np.log(close_b.shift(ventana_asimetria))

    abs_ret_a = ret_a.abs()
    abs_ret_b = ret_b.abs()

    # Dislocación de una sola pata: una pata se mueve mucho más que la otra
    denom_a = abs_ret_b.replace(0.0, np.nan)
    denom_b = abs_ret_a.replace(0.0, np.nan)
    ratio_a_sobre_b = abs_ret_a / denom_a
    ratio_b_sobre_a = abs_ret_b / denom_b

    asimetria_a = ratio_a_sobre_b > ratio_asimetria  # la pata A domina el movimiento
    asimetria_b = ratio_b_sobre_a > ratio_asimetria  # la pata B domina el movimiento
    dislocacion_una_pata = (asimetria_a | asimetria_b).fillna(False)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["dislocacion_una_pata"] = dislocacion_una_pata
    out["umbral_z_actual"] = umbral_z
    out["umbral_salida_actual"] = umbral_salida
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, ventana_asimetria, ratio_asimetria):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, ventana_asimetria, ratio_asimetria)
    z = ind["z"]
    dislocacion = ind["dislocacion_una_pata"]

    z_valido = z.notna()

    spread_barato = (z < -umbral_z) & dislocacion & z_valido
    spread_caro = (z > umbral_z) & dislocacion & z_valido

    entradas_largo = spread_barato & ~spread_caro
    entradas_corto = spread_caro & ~spread_barato

    reversion = (z.abs() < umbral_salida) & z_valido

    salidas_largo = reversion
    salidas_corto = reversion

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto