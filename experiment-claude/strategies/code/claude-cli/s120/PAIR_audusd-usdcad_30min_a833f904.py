import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _spread_z(df_a, df_b, lookback, z_n):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Retorno acumulado de la divisa commodity contra el dólar en ambos casos.
    r_a = close_a / close_a.shift(lookback) - 1.0
    r_c = close_b.shift(lookback) / close_b - 1.0

    spread = r_a - r_c
    media = spread.rolling(z_n).mean()
    desv = spread.rolling(z_n).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    return spread, media, desv, z


def indicators(df_a, df_b, lookback, z_n, z_entrada, z_salida, hold_max):
    spread, media, desv, z = _spread_z(df_a, df_b, lookback, z_n)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = df_a["close"] / df_a["close"].shift(lookback) - 1.0
    out["ret_c_inv"] = df_b["close"].shift(lookback) / df_b["close"] - 1.0
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["z_entrada"] = z_entrada
    out["z_salida"] = z_salida
    return out


def generate_signals(df_a, df_b, lookback, z_n, z_entrada, z_salida, hold_max):
    spread, media, desv, z = _spread_z(df_a, df_b, lookback, z_n)

    z_prev = z.shift(1)

    entradas_largo = (z < -z_entrada).fillna(False)
    entradas_corto = (z > z_entrada).fillna(False)

    # Salida por reversión al umbral de salida.
    salida_z = (z.abs() < z_salida).fillna(False)

    # Salida por tiempo máximo de holding: se calcula a partir de las barras
    # transcurridas desde la última entrada del mismo signo, usando solo
    # información ya conocida en la barra actual (sin mirar al futuro).
    n = len(df_a)
    idx = df_a.index

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salida_z_arr = salida_z.to_numpy()

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    en_largo = False
    en_corto = False
    barras_desde_entrada = 0

    for i in range(n):
        cerrado_este_paso = False

        if en_largo:
            barras_desde_entrada += 1
            if salida_z_arr[i] or barras_desde_entrada >= hold_max:
                salidas_largo_arr[i] = True
                en_largo = False
                cerrado_este_paso = True
        elif en_corto:
            barras_desde_entrada += 1
            if salida_z_arr[i] or barras_desde_entrada >= hold_max:
                salidas_corto_arr[i] = True
                en_corto = False
                cerrado_este_paso = True

        if not en_largo and not en_corto:
            if entradas_largo_arr[i] and not cerrado_este_paso:
                en_largo = True
                barras_desde_entrada = 0
            elif entradas_corto_arr[i] and not cerrado_este_paso:
                en_corto = True
                barras_desde_entrada = 0

    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    # Garantizar exclusividad: si hay entrada en un sentido, se anula
    # cualquier señal contraria en la misma barra (no debería ocurrir por
    # construcción del z-score, pero se blinda explícitamente).
    entradas_largo = entradas_largo & ~entradas_corto
    entradas_corto = entradas_corto & ~entradas_largo

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto