import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vent": (20, 200, "int"),
    "z_entrada": (0.5, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (6, 96, "int"),
}


def _common_log_spread(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    log_spread = np.log(close_a) - np.log(close_b)
    return log_spread, idx


def indicators(df_a, df_b, vent, z_entrada, z_salida, hold_max):
    log_spread, idx = _common_log_spread(df_a, df_b)

    media = log_spread.rolling(window=vent, min_periods=vent).mean()
    d = log_spread - media

    retornos = log_spread.diff()
    sigma_ret = retornos.rolling(window=vent, min_periods=vent).std()
    sigma = sigma_ret * np.sqrt(vent)

    z = d / sigma.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "log_spread": log_spread,
            "media": media,
            "d": d,
            "sigma": sigma,
            "z": z,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, vent, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, vent, z_entrada, z_salida, hold_max)
    z = ind["z"]
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna()

    # Entradas: spread barato -> largo spread (comprar A, vender B)
    entradas_largo[valid] = z[valid] < -z_entrada
    # Spread caro -> corto spread (vender A, comprar B)
    entradas_corto[valid] = z[valid] > z_entrada

    # Nunca al mismo tiempo (por construcción no se superponen, pero se fuerza)
    conflicto = entradas_largo & entradas_corto
    entradas_largo[conflicto] = False
    entradas_corto[conflicto] = False

    # Simulación de posición para calcular salidas (reversión a |z|<=z_salida
    # o tiempo máximo en barras desde la entrada)
    posicion = 0  # 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    entradas_largo_vals = entradas_largo.to_numpy()
    entradas_corto_vals = entradas_corto.to_numpy()
    salidas_largo_vals = salidas_largo.to_numpy()
    salidas_corto_vals = salidas_corto.to_numpy()

    n = len(idx)
    for i in range(n):
        zi = z_vals[i]

        if posicion == 1:
            barras_en_pos += 1
            salir = False
            if not np.isnan(zi) and abs(zi) <= z_salida:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_largo_vals[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = False
            if not np.isnan(zi) and abs(zi) <= z_salida:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_corto_vals[i] = True
                posicion = 0
                barras_en_pos = 0

        # Solo se puede entrar si estamos fuera de posición
        if posicion == 0:
            if entradas_largo_vals[i]:
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                posicion = -1
                barras_en_pos = 0
            else:
                entradas_largo_vals[i] = False
                entradas_corto_vals[i] = False
        else:
            # ya en posición: no se permite nueva entrada simultánea
            entradas_largo_vals[i] = False
            entradas_corto_vals[i] = False

    entradas_largo = pd.Series(entradas_largo_vals, index=idx)
    salidas_largo = pd.Series(salidas_largo_vals, index=idx)
    entradas_corto = pd.Series(entradas_corto_vals, index=idx)
    salidas_corto = pd.Series(salidas_corto_vals, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto