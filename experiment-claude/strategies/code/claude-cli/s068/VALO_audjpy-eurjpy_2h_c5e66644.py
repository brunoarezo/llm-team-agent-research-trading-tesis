import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (10, 100, "int"),      # nº de barras de 2h para media/desviación del spread
    "z_in": (1.0, 3.0, "float"),      # umbral de entrada (apertura del residuo)
    "z_out": (0.1, 1.0, "float"),     # umbral de salida por reversión (cierre del residuo)
    "z_stop": (2.5, 5.0, "float"),    # umbral de salida por invalidación (el residuo pasa a ser información)
}


def _spread_z(df_a, df_b, ventana):
    """Índice común, spread log y su z-score sobre ventana móvil, sin fuga de futuro."""
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv
    z_prev = z.shift(1)

    return idx, spread, media, desv, z, z_prev


def indicators(df_a, df_b, ventana, z_in, z_out, z_stop):
    idx, spread, media, desv, z, z_prev = _spread_z(df_a, df_b, ventana)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["z_prev"] = z_prev
    # bandas expuestas para trazabilidad de los parámetros de umbral
    out["banda_entrada_sup"] = z_in
    out["banda_entrada_inf"] = -z_in
    out["banda_salida"] = z_out
    out["banda_stop"] = z_stop
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, z_stop):
    idx, spread, media, desv, z, z_prev = _spread_z(df_a, df_b, ventana)

    valid = z.notna() & z_prev.notna()

    # Spread barato: largo audjpy / corto eurjpy.
    # z muy negativo (por debajo de -z_in) y ya girando hacia arriba (z_prev < z):
    # el residuo dejó de ampliarse, giro materializado.
    entradas_largo = valid & (z < -z_in) & (z_prev < z)

    # Spread caro: corto audjpy / largo eurjpy.
    # z muy positivo (por encima de z_in) y ya girando hacia abajo (z_prev > z).
    entradas_corto = valid & (z > z_in) & (z_prev > z)

    # Cierre por reversión completa o por invalidación (el residuo se ha vuelto informativo).
    cierre = valid & ((z.abs() < z_out) | (z.abs() > z_stop))

    salidas_largo = cierre.copy()
    salidas_corto = cierre.copy()

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto