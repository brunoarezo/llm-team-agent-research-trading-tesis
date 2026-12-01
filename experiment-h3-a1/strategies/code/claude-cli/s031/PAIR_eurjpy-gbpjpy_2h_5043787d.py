import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "k_entrada": (1.0, 3.0, "float"),
    "k_salida": (0.1, 0.9, "float"),
    "k_stop": (3.5, 7.0, "float"),
}


def _zscore_spread(df_a, df_b, ventana):
    """Log-ratio eurjpy/gbpjpy y su z-score sobre media movil, sin usar
    ningun dato posterior a la barra actual (rolling trailing + shift(1))."""
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std()
    sigma_valida = sigma.replace(0.0, np.nan)

    z = (spread - media) / sigma_valida
    z_prev = z.shift(1)

    return idx, spread, media, sigma, z, z_prev


def indicators(df_a, df_b, ventana, k_entrada, k_salida, k_stop):
    idx, spread, media, sigma, z, z_prev = _zscore_spread(df_a, df_b, ventana)

    out = pd.DataFrame(
        {
            "spread_log": spread,
            "media_movil": media,
            "sigma": sigma,
            "z": z,
            "z_prev": z_prev,
        },
        index=idx,
    )
    return out.reindex(df_a.index)


def generate_signals(df_a, df_b, ventana, k_entrada, k_salida, k_stop):
    idx, spread, media, sigma, z, z_prev = _zscore_spread(df_a, df_b, ventana)

    # Entrada solo dentro de la banda [k_entrada, k_stop): si el desacople
    # ya supera k_stop no se considera transitorio y no se abre posicion
    # nueva (evita, ademas, que entrada y stop se disparen a la vez).
    entradas_largo = (
        (z <= -k_entrada) & (z > -k_stop) & (z > z_prev)
    )
    entradas_corto = (
        (z >= k_entrada) & (z < k_stop) & (z < z_prev)
    )

    z_abs = z.abs()
    cierre_por_reversion_o_stop = (z_abs <= k_salida) | (z_abs >= k_stop)

    salidas_largo = cierre_por_reversion_o_stop
    salidas_corto = cierre_por_reversion_o_stop

    entradas_largo = entradas_largo.fillna(False).reindex(df_a.index, fill_value=False)
    entradas_corto = entradas_corto.fillna(False).reindex(df_a.index, fill_value=False)
    salidas_largo = salidas_largo.fillna(False).reindex(df_a.index, fill_value=False)
    salidas_corto = salidas_corto.fillna(False).reindex(df_a.index, fill_value=False)

    # Garantia de exclusividad: k_salida < k_entrada <= k_stop por rango de
    # PARAM_SPACE, y la entrada excluye la zona >= k_stop, de modo que
    # entrada y salida del mismo lado nunca coinciden en la misma barra.
    entradas_corto = entradas_corto & ~entradas_largo

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto