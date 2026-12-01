import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (15, 90, "int"),
    "n_z": (30, 120, "int"),
    "k_entrada": (1.2, 3.0, "float"),
    "k_salida": (0.1, 1.0, "float"),
    "k_stop": (3.0, 6.0, "float"),
}


def _spread(df_a, df_b, n_lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    ret_a = log_a - log_a.shift(n_lookback)
    ret_b = log_b - log_b.shift(n_lookback)
    spread = ret_a - ret_b
    return spread


def indicators(df_a, df_b, n_lookback, n_z, k_entrada, k_salida, k_stop):
    spread = _spread(df_a, df_b, n_lookback)
    media = spread.rolling(window=n_z, min_periods=n_z).mean()
    desv = spread.rolling(window=n_z, min_periods=n_z).std()
    z = (spread - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["k_entrada"] = k_entrada
    out["k_salida"] = k_salida
    out["k_stop"] = k_stop
    return out


def generate_signals(df_a, df_b, n_lookback, n_z, k_entrada, k_salida, k_stop):
    ind = indicators(df_a, df_b, n_lookback, n_z, k_entrada, k_salida, k_stop)
    z = ind["z"]

    entradas_largo = (z < -k_entrada).fillna(False)
    entradas_corto = (z > k_entrada).fillna(False)

    salidas_largo = ((z > -k_salida) | (z < -k_stop)).fillna(False)
    salidas_corto = ((z < k_salida) | (z > k_stop)).fillna(False)

    # aseguramos exclusividad estricta entre entradas
    conflicto_entrada = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto_entrada
    entradas_corto = entradas_corto & ~conflicto_entrada

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto