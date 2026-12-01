import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_win": (100, 600, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "z_stop": (2.5, 5.0, "float"),
}


def indicators(df_a, df_b, n_win, z_in, z_out, z_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b

    mean = spread.rolling(window=n_win, min_periods=n_win).mean()
    std = spread.rolling(window=n_win, min_periods=n_win).std()

    zscore = (spread - mean) / std.replace(0.0, np.nan)

    out = pd.DataFrame(index=spread.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore

    return out


def generate_signals(df_a, df_b, n_win, z_in, z_out, z_stop):
    ind = indicators(df_a, df_b, n_win, z_in, z_out, z_stop)
    z = ind["zscore"]

    z_prev = z.shift(1)

    idx = z.index
    valid = z.notna() & z_prev.notna()

    entradas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Entrada largo del spread: z cruza por debajo de -z_in (spread barato)
    entradas_largo[valid] = (z_prev >= -z_in) & (z < -z_in)
    entradas_largo[valid] &= (z >= -z_stop)

    # Entrada corto del spread: z cruza por encima de +z_in (spread caro)
    entradas_corto[valid] = (z_prev <= z_in) & (z > z_in)
    entradas_corto[valid] &= (z <= z_stop)

    # Salida largo: z vuelve a cruzar hacia arriba -z_out (reversion) o cae por debajo de -z_stop (stop)
    salida_largo_reversion = pd.Series(False, index=idx)
    salida_largo_reversion[valid] = (z_prev < -z_out) & (z >= -z_out)
    salida_largo_stop = pd.Series(False, index=idx)
    salida_largo_stop[valid] = (z_prev >= -z_stop) & (z < -z_stop)
    salidas_largo = salida_largo_reversion | salida_largo_stop

    # Salida corto: z vuelve a cruzar hacia abajo +z_out (reversion) o supera +z_stop (stop)
    salida_corto_reversion = pd.Series(False, index=idx)
    salida_corto_reversion[valid] = (z_prev > z_out) & (z <= z_out)
    salida_corto_stop = pd.Series(False, index=idx)
    salida_corto_stop[valid] = (z_prev <= z_stop) & (z > z_stop)
    salidas_corto = salida_corto_reversion | salida_corto_stop

    # Asegurar exclusividad: entrada largo y entrada corto no pueden coincidir
    # (por construcción no pueden, ya que z no puede ser simultaneamente < -z_in y > z_in)
    conflicto_entrada = entradas_largo & entradas_corto
    entradas_largo &= ~conflicto_entrada
    entradas_corto &= ~conflicto_entrada

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto